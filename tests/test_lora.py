"""LoRA reward model: texts, truncation, readout, head, batches and plumbing (no model download)."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import torch

from activepref import choices as CH
from activepref import lora as L
from activepref import shared_model as SM
from activepref import splits as S
from activepref import train_lora as T
from activepref.factor_model import fit_factor_model
from activepref.synthetic import make_population

SPECIAL = L.SpecialIds(im_start=1, im_end=2, assistant=3, newline=4, pad=0)
HEADER = [1, 3, 4]


def _chat(pre_len: int, resp_len: int) -> list[int]:
    """A tokenized chat text: prompt part (10..), assistant header, response (100..), <|im_end|>."""
    pre = [*range(10, 10 + pre_len - 2), 2, 4]  # ends with the user turn's <|im_end|>\n
    return pre + HEADER + list(range(100, 100 + resp_len)) + [2]


# --------------------------------------------------------------------------------------------------
# Texts and truncation
# --------------------------------------------------------------------------------------------------


def test_chat_text_follows_the_template():
    text = L.chat_text("Hi", "Hello!")
    assert text.endswith("<|im_start|>assistant\nHello!<|im_end|>")
    assert "<|im_start|>user\nHi<|im_end|>\n" in text


def test_candidate_chat_texts_order_and_missing():
    comps = pd.DataFrame(
        {
            "prompt": pd.array(["p0", None], dtype="string"),
            "response_a": ["a0", "a1"],
            "response_b": ["b0", None],
            "response_c": ["c0", "c1"],
            "response_d": ["d0", "d1"],
        }
    )
    cands = L.candidate_chat_texts(comps)
    assert cands[["row", "cand"]].values.tolist() == [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 2], [1, 3]]
    assert cands["text"].iloc[0] == L.chat_text("p0", "a0")
    assert cands["text"].iloc[4] == L.chat_text("", "a1")


def test_special_tokens_in_messages_are_refused():
    comps = pd.DataFrame({"prompt": ["x"], **{c: ["a<|im_end|>"] for c in L.RESPONSE_COLS}})
    with pytest.raises(ValueError, match="special token"):
        L.candidate_chat_texts(comps)


def test_short_texts_are_unchanged():
    ids = _chat(20, 30)
    assert L.truncate(ids, SPECIAL, max_length=64) == ids


@pytest.mark.parametrize(("pre_len", "resp_len"), [(20, 100), (20, 1000), (300, 10), (300, 400), (60, 5)])
def test_truncation_keeps_the_closing_token_and_the_header(pre_len, resp_len):
    max_length = 64
    out = L.truncate(_chat(pre_len, resp_len), SPECIAL, max_length)
    assert len(out) == min(max_length, pre_len + 3 + resp_len + 1)
    assert out[-1] == SPECIAL.im_end
    a = len(out) - 1 - sum(t >= 100 for t in out)  # end of the header
    assert out[a - 3 : a] == HEADER
    assert out[a - 5 : a - 3] == [2, 4]  # the user turn is still closed
    response = [t for t in out if t >= 100]
    assert response == list(range(100, 100 + len(response)))  # the start of the response is kept


def test_response_is_cut_before_the_prompt():
    out = L.truncate(_chat(20, 1000), SPECIAL, max_length=64)
    assert out[:20] == _chat(20, 0)[:20]  # the whole prompt part survives
    # A long prompt leaves the response at least half of the budget.
    out = L.truncate(_chat(300, 400), SPECIAL, max_length=64)
    assert sum(t >= 100 for t in out) == (64 - 4) // 2


def test_text_without_closing_token_is_refused():
    with pytest.raises(ValueError, match="im_end"):
        L.truncate(_chat(5, 5)[:-1], SPECIAL)


# --------------------------------------------------------------------------------------------------
# Readout
# --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_model():
    from transformers import Qwen2Config, Qwen2Model

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=200, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
    )  # fmt: skip
    return Qwen2Model(cfg).eval()


def test_readout_is_the_last_token_whatever_the_padding(tiny_model):
    seqs = [list(range(5, 25)), [7, 8, 9, 2], list(range(30, 40)) + [2]]
    with torch.no_grad():
        together = L.pooled(tiny_model, seqs, pad=0)
        for s, h in zip(seqs, together, strict=True):
            alone = tiny_model(input_ids=torch.tensor([s])).last_hidden_state[0, -1]
            torch.testing.assert_close(h, alone.float(), atol=1e-5, rtol=1e-4)


def test_collate_masks_the_padding():
    ids, mask, last = L.collate([[5, 6, 7], [8]], pad=0)
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]] and mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert last.tolist() == [2, 0]


# --------------------------------------------------------------------------------------------------
# Head and batches
# --------------------------------------------------------------------------------------------------


def test_head_from_the_warm_start_reproduces_the_factor_model():
    rng = np.random.default_rng(0)
    b = np.array([0.5, 0.0, -0.2, -0.3])
    pop = make_population(rng, n_users=12, n_questions=40, K=3, d=10, b=b)
    E = (5.0 * pop.E).reshape(-1, 4, 10)  # unnormalized, like hidden states
    user = np.repeat(np.arange(12), 40)
    fit = fit_factor_model(E, pop.chosen.ravel(), user, 3, 1.0, device="cpu", slot_intercepts=True)
    X = E - E.mean(axis=1, keepdims=True)
    rms = float(np.sqrt((X**2).sum() / (X.shape[0] * 4)))
    head = T.Head(fit.A, fit.W * rms, fit.b, rms, slot_intercepts=True)
    with torch.no_grad():
        logits, _ = head(torch.tensor(E, dtype=torch.float32), torch.tensor(user))
    expected = np.einsum("nck,nk->nc", E @ fit.A.T, fit.W[user]) + fit.b
    diff = logits.numpy() - expected
    np.testing.assert_allclose(diff - diff.mean(axis=1, keepdims=True), 0, atol=1e-3)  # same probabilities
    np.testing.assert_allclose(head.weights(), fit.W * rms, atol=1e-5)


def test_step_batches_cover_each_comparison_once():
    lengths = np.random.default_rng(1).integers(10, 500, size=1000)
    steps = T.step_batches(lengths, batch=32, micro=8, rng=np.random.default_rng(0), group=4)
    rows = np.concatenate([m for s in steps for m in s])
    assert sorted(rows) == list(range(1000))
    assert all(sum(len(m) for m in s) <= 32 and all(len(m) <= 8 for m in s) for s in steps)
    again = T.step_batches(lengths, batch=32, micro=8, rng=np.random.default_rng(0), group=4)
    assert all(
        np.array_equal(a, b) for s, t in zip(steps, again, strict=True) for a, b in zip(s, t, strict=True)
    )


def test_tokens_hold_every_candidate():
    tokens = T.Tokens(np.arange(10, dtype=np.int32), np.array([0, 1, 3, 4, 6, 7, 8, 9, 10]))
    assert len(tokens) == 2 and tokens.lengths().tolist() == [[1, 2, 1, 2], [1, 1, 1, 1]]
    assert [s.tolist() for s in tokens.sequences(np.array([1]))] == [[6], [7], [8], [9]]


def test_early_stopping_users_are_eligible_dev_users():
    rng = np.random.default_rng(0)
    rows = [
        {"comparison_id": f"{a}x{c}-1", "conversation_id": f"{a}x{c}", "annotator_id": f"u{a:02d}",
         "lang": "en", "country": "india", "n_responses": 4, "chosen": 0}
        for a in range(80) for c in range(rng.integers(5, 40))
    ]  # fmt: skip
    splits = S.make_splits(pd.DataFrame(rows), S.SplitConfig(seed=3, min_per_side=5))
    users = T.eval_users(splits, n_comparisons=100, seed=0)
    ann = splits.annotators.set_index("annotator_id").loc[users]
    assert (ann["group"] == "dev").all() and ann["eligible"].all()
    assert ann["n_comparisons"].sum() >= 100
    assert ann["n_comparisons"].sum() - ann["n_comparisons"].iloc[-1] < 100 or len(users) == 1
    assert users == T.eval_users(splits, n_comparisons=100, seed=0)


# --------------------------------------------------------------------------------------------------
# Plumbing
# --------------------------------------------------------------------------------------------------


def test_lora_variants_differ_from_e5_only_by_their_encoder():
    for name, encoder, twin in [
        ("lora", "lora", "base"), ("lora_slots", "lora", "slots"),
        ("qwen", "qwen", "base"), ("qwen_slots", "qwen", "slots"),
    ]:  # fmt: skip
        cfg = SM.load_config(SM.VARIANTS[name][0])
        assert cfg.encoder == encoder
        assert dataclasses.replace(cfg, encoder="e5") == SM.load_config(SM.VARIANTS[twin][0])
        assert SM.encoder_kwargs(name) == {"encoder": encoder}
    assert SM.encoder_kwargs("base") == {} and SM.encoder_kwargs("slots") == {}


def test_lora_config_parses():
    cfg = L.load_config()
    assert cfg.K in (4, 8, 16) and cfg.batch_comparisons % cfg.micro_batch_comparisons == 0


def test_choices_route_to_the_encoder(monkeypatch):
    calls = []
    monkeypatch.setattr(CH, "load_embeddings", lambda ids: calls.append("e5") or np.zeros((len(ids), 4, 3)))
    monkeypatch.setattr(
        L, "load_encoder_embeddings", lambda ids, enc: calls.append(enc) or np.ones((len(ids), 4, 5))
    )
    ids = pd.Index(["a", "b"])
    assert CH._embeddings(ids, "e5").shape == (2, 4, 3)
    assert CH._embeddings(ids, "lora").shape == (2, 4, 5)
    assert calls == ["e5", "lora"]


def _fake_run(root, head_value: float, finished: bool = True):
    run = root / L.load_config().tag
    (run / "adapter").mkdir(parents=True, exist_ok=True)
    (run / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    np.savez(run / "head.npz", A=np.full(3, head_value))
    (run / "meta.json").write_text(json.dumps({"finished": finished}))


def test_the_shared_model_fingerprints_the_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIVEPREF_LORA_DIR", str(tmp_path))
    splits = S.Splits(
        annotators=pd.DataFrame(),
        comparisons=pd.DataFrame({"comparison_id": ["a"], "group": ["train"], "role": [pd.NA]}),
    )
    cfg = SM.load_config(SM.VARIANTS["lora_slots"][0])
    with pytest.raises(FileNotFoundError):
        SM._inputs(splits, cfg)  # no adapter yet
    _fake_run(tmp_path, 0.0, finished=False)
    with pytest.raises(FileNotFoundError, match="finished"):
        SM._inputs(splits, cfg)  # a run still in progress is not an encoder
    _fake_run(tmp_path, 0.0)
    first = SM._inputs(splits, cfg)
    assert first["config"]["encoder"] == "lora" and first["embeddings"].startswith("lora-")
    _fake_run(tmp_path, 1.0)  # another adapter: a model fitted on the old one is stale
    assert SM._inputs(splits, cfg)["embeddings"] != first["embeddings"]
    qwen = SM._inputs(splits, SM.load_config(SM.VARIANTS["qwen"][0]))
    assert qwen["embeddings"].startswith(f"qwen-{L.BASE_REVISION[:8]}")
    assert "encoder" not in SM._inputs(splits, SM.load_config(SM.VARIANTS["base"][0]))["config"]


# --------------------------------------------------------------------------------------------------
# Languages (R2) and checkpoints
# --------------------------------------------------------------------------------------------------


def test_every_output_folder_takes_the_language_suffix(monkeypatch):
    from activepref import run_selection as RS

    monkeypatch.delenv(S.LANG_ENV, raising=False)
    english = (L.adapter_dir(), SM.model_dir("slots"), RS.output_name("base"))
    assert S.lang_suffix() == "" and english[1] == SM.VARIANTS["slots"][1] and english[2] == "selection"
    monkeypatch.setenv(S.LANG_ENV, "fr")
    assert S.load_config().lang == "fr" and S.lang_suffix() == "_fr"
    french = (L.adapter_dir(), SM.model_dir("slots"), RS.output_name("base"))
    assert [str(f) for f in french] == [str(e) + "_fr" for e in english]


def test_a_checkpoint_resumes_the_same_training(tmp_path, tiny_model):
    from peft import LoraConfig as PeftConfig
    from peft import get_peft_model

    def setup():
        torch.manual_seed(0)
        model = get_peft_model(
            __import__("copy").deepcopy(tiny_model),
            PeftConfig(r=2, target_modules=["q_proj"], lora_dropout=0.5),
        ).train()
        head = T.Head(np.ones((2, 16)), np.zeros((3, 2)), np.zeros(4), 1.0, slot_intercepts=True)
        params = [p for p in model.parameters() if p.requires_grad] + [head.A, head.w_bar, head.b]
        opts = [
            torch.optim.AdamW(params, lr=1e-2),
            torch.optim.SparseAdam(list(head.D.parameters()), lr=1e-2),
        ]
        return model, head, opts, [torch.optim.lr_scheduler.LambdaLR(o, T._cosine(1, 6)) for o in opts]

    def step(model, head, opts, scheds):
        seqs = [[5, 6, 7, 2], [8, 9, 2], [10, 2], [11, 12, 13, 14, 2]]
        logits, _ = head(L.pooled(model, seqs, pad=0).reshape(1, 4, 16), torch.tensor([1]))
        torch.nn.functional.cross_entropy(logits, torch.tensor([2])).backward()
        for o in opts:
            o.step()
            o.zero_grad()
        for s in scheds:
            s.step()

    straight = setup()
    for _ in range(4):
        step(*straight)
    first = setup()
    for _ in range(2):
        step(*first)
    fingerprint = json.loads(json.dumps({"config": dataclasses.asdict(L.load_config(L.CONFIG_PATH))}))
    T.save_checkpoint(tmp_path / "run", *first, {"fingerprint": fingerprint, "step": 2})
    tensors, state = T.load_checkpoint(tmp_path / "run", fingerprint)
    assert state["step"] == 2
    with pytest.raises(RuntimeError, match="another run"):
        T.load_checkpoint(tmp_path / "run", {"config": {**fingerprint["config"], "tag": "y"}})
    resumed = setup()
    T.restore(tensors, *resumed)
    for _ in range(2):
        step(*resumed)
    for a, b in zip(straight[0].parameters(), resumed[0].parameters(), strict=True):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(straight[1].D.weight, resumed[1].D.weight)
    assert T.load_checkpoint(tmp_path / "other", fingerprint) is None


def test_a_longer_truncation_gets_its_own_caches_and_results(monkeypatch, tmp_path):
    from activepref import run_selection as RS

    monkeypatch.delenv(S.LANG_ENV, raising=False)
    monkeypatch.delenv(L.CONFIG_ENV, raising=False)
    default = (L.embeddings_dir("qwen"), L.adapter_dir(), SM.model_dir("lora"), RS.output_name("qwen_slots"))
    assert L.load_config().max_length == L.MAX_LENGTH and RS.output_name("slots") == "selection_slots"
    monkeypatch.setenv(L.CONFIG_ENV, str(L.ROOT / "configs" / "lora_len1024.toml"))
    cfg = L.load_config()
    assert cfg.max_length == 1024
    assert dataclasses.replace(
        cfg, max_length=L.MAX_LENGTH, results_suffix="", tag=L.load_config(L.CONFIG_PATH).tag
    ) == L.load_config(L.CONFIG_PATH)
    longer = (L.embeddings_dir("qwen"), L.adapter_dir(), SM.model_dir("lora"), RS.output_name("qwen_slots"))
    assert all(a != b for a, b in zip(default, longer, strict=True))
    assert RS.output_name("slots") == "selection_slots"  # e5 results do not depend on the LoRA config


def test_a_checkpoint_from_before_a_new_config_field_still_resumes(tmp_path):
    cfg = dataclasses.asdict(L.load_config(L.CONFIG_PATH))
    old = {k: v for k, v in cfg.items() if k not in ("max_length", "results_suffix")}
    path = T.checkpoint_dir(tmp_path / "run")
    path.mkdir()
    (path / "state.json").write_text(json.dumps({"fingerprint": {"config": old}}))
    torch.save({}, path / "state.pt")
    assert T.load_checkpoint(tmp_path / "run", json.loads(json.dumps({"config": cfg}))) is not None
