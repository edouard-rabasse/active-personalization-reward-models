"""Qwen2.5-0.5B-Instruct as the encoder of the shared model, frozen (``qwen``) or with a LoRA adapter
trained on the shared model's objective (``lora``, see ``activepref.train_lora``).

    from activepref.lora import load_encoder_embeddings
    H = load_encoder_embeddings(comps["comparison_id"], "lora")   # (n, 4, 896) float32

``uv run encode-lora --encoder qwen`` (or ``lora``) writes the cache of every candidate of the English
split comparisons, in the same format as the e5 cache (``embeddings.npy``, ``index.parquet``,
``meta.json``), so the shared model and the selection replay run on it unchanged.

Input, one per candidate: the chat template of the model with the current turn's prompt as the user
message and the response as the assistant message, ending with the ``<|im_end|>`` that closes the
assistant turn (no trailing newline). Earlier turns are left out, as with e5: their chosen responses
would reveal answers the replay has not asked for yet.

Readout: the last layer's hidden state (after the final RMSNorm) at that closing token, the usual
reward-model readout of a causal LM. A candidate longer than ``MAX_LENGTH`` tokens loses the end of its
response (and, if the prompt alone is too long, the end of its prompt), and the closing token is put
back, so the readout is always at the same token.

Everything here lives under ``lora_root()`` (``$ACTIVEPREF_LORA_DIR``, else ``<data>/lora``), which can
point to a local disk: the adapter of a run in ``<root>/<tag>/``, the caches in
``<root>/<run or qwen-base>/<encoder name>-<processed data dir>-e<LORA_EMBEDDING_VERSION>/``. For R2
(``$ACTIVEPREF_LANG``), the tag and the cache folders take the language suffix: ``<tag>_fr/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from activepref.data import PROCESSING_VERSION, RESPONSE_COLS, REVISION, data_dir, processed_dir

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DIM = 896
MAX_LENGTH = 512
# Bump whenever the text format, the truncation, the readout or the storage changes.
LORA_EMBEDDING_VERSION = 1
ENCODERS = ("qwen", "lora")  # frozen base model, base model + the adapter of configs/lora.toml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "lora.toml"
CONFIG_ENV = "ACTIVEPREF_LORA_CONFIG"

# The chat template of the model for one user turn and one assistant turn (with its default system
# message), checked against ``apply_chat_template`` when the tokenizer is loaded.
SYSTEM = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
)
CHAT_FORMAT = SYSTEM + "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
SPECIAL_TEXT = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
TEXT_FORMAT = (
    "Qwen2.5 chat template, user = prompt, assistant = response, ends at <|im_end|> (current turn only)"
)


@dataclass(frozen=True)
class LoraConfig:
    tag: str
    seed: int
    rank: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]
    K: int
    lam: float
    slot_intercepts: bool
    epochs: int
    batch_comparisons: int
    micro_batch_comparisons: int
    lr_lora: float
    lr_head: float
    lr_users: float
    warmup: float
    max_grad_norm: float
    eval_every: int
    eval_comparisons: int
    patience: int
    prior_eps: float
    keep: str = "last"  # the adapter handed to the encoder: "last" (end of training) or "best" (dev monitor)
    max_length: int = MAX_LENGTH  # tokens per candidate, the closing token included
    # Appended to the result folders of the qwen and lora variants, so that a config with another
    # max_length (whose frozen-Qwen features differ too) does not overwrite the default one's results.
    results_suffix: str = ""


def load_config(path: str | Path | None = None) -> LoraConfig:
    """``path``, else ``$ACTIVEPREF_LORA_CONFIG``, else ``configs/lora.toml``."""
    path = path or os.environ.get(CONFIG_ENV) or CONFIG_PATH
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return LoraConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


# --------------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------------


def lora_root() -> Path:
    env = os.environ.get("ACTIVEPREF_LORA_DIR")
    return Path(env) if env else data_dir() / "lora"


def run_tag() -> str:
    """The config's tag, plus the language suffix (``splits.lang_suffix``): one adapter per language."""
    from activepref.splits import lang_suffix

    return load_config().tag + lang_suffix()


def adapter_dir(tag: str | None = None) -> Path:
    """Where a training run writes its adapter (``adapter/``), head (``head.npz``) and ``meta.json``."""
    return lora_root() / (tag or run_tag())


def adapter_sha256(path: Path) -> str:
    """Fingerprint of a trained adapter: its weights and its training head."""
    h = hashlib.sha256()
    for name in ("adapter/adapter_model.safetensors", "head.npz"):
        h.update((path / name).read_bytes())
    return h.hexdigest()


def encoder_name(encoder: str) -> str:
    """A short name that identifies the encoder's weights: the base revision, plus the adapter's
    fingerprint for ``lora``. A cache, and a shared model, built from other weights get another name."""
    if encoder == "qwen":
        return f"qwen-{BASE_REVISION[:8]}"
    if encoder == "lora":
        path = adapter_dir()
        meta = path / "meta.json"
        if not meta.exists() or not json.loads(meta.read_text()).get("finished"):
            raise FileNotFoundError(f"no finished training run in {path}: run `uv run train-lora`")
        return f"lora-{path.name}-{adapter_sha256(path)[:12]}"
    raise ValueError(f"unknown encoder {encoder!r}, expected one of {ENCODERS}")


def embeddings_dir(encoder: str) -> Path:
    from activepref.splits import lang_suffix

    name = encoder_name(encoder)
    max_length = load_config().max_length
    if encoder == "qwen" and max_length != MAX_LENGTH:
        name += f"-len{max_length}"  # the frozen features depend on the truncation too
    sub = "qwen-base" if encoder == "qwen" else run_tag()
    return lora_root() / sub / f"{name}-{processed_dir().name}-e{LORA_EMBEDDING_VERSION}{lang_suffix()}"


# --------------------------------------------------------------------------------------------------
# Texts and tokens
# --------------------------------------------------------------------------------------------------


def chat_text(prompt: str, response: str) -> str:
    return CHAT_FORMAT.format(prompt=prompt, response=response)


def candidate_chat_texts(comps: pd.DataFrame) -> pd.DataFrame:
    """One row per non-empty candidate, sorted by (``row``, ``cand``), as ``embeddings.candidate_texts``
    but with the chat-template text. Raises if a message holds a special token of the template."""
    prompt = comps["prompt"].fillna("").to_numpy(dtype=object)
    parts = []
    for j, col in enumerate(RESPONSE_COLS):
        rows = np.flatnonzero(comps[col].notna().to_numpy())
        responses = comps[col].to_numpy(dtype=object)[rows]
        text = [chat_text(p, r) for p, r in zip(prompt[rows], responses, strict=True)]
        parts.append(pd.DataFrame({"row": rows, "cand": j, "text": text}))
    out = pd.concat(parts, ignore_index=True).sort_values(["row", "cand"], ignore_index=True)
    out["cand"] = out["cand"].astype("int8")
    content = pd.concat([comps["prompt"].fillna(""), *(comps[c].fillna("") for c in RESPONSE_COLS)])
    bad = content.str.contains("|".join(s.replace("|", r"\|") for s in SPECIAL_TEXT), regex=True)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} message(s) hold a special token of the chat template")
    return out


@dataclass(frozen=True)
class SpecialIds:
    im_start: int
    im_end: int
    assistant: int
    newline: int
    pad: int

    @property
    def assistant_header(self) -> tuple[int, int, int]:
        return (self.im_start, self.assistant, self.newline)


def truncate(ids: Sequence[int], special: SpecialIds, max_length: int = MAX_LENGTH) -> list[int]:
    """Cut a tokenized chat text to ``max_length`` tokens, keeping the closing ``<|im_end|>``.

    The response loses its end first. The prompt is cut too (keeping its start and the user turn's
    closing ``<|im_end|>\\n``) only if it would leave the response fewer than half the tokens.
    """
    ids = list(ids)
    if ids[-1] != special.im_end:
        raise ValueError("a chat text must end with <|im_end|>")
    if len(ids) <= max_length:
        return ids
    header = list(special.assistant_header)
    a = next(i for i in range(len(ids) - 3, -1, -1) if ids[i : i + 3] == header)
    pre, response = ids[:a], ids[a + 3 : -1]
    budget = max_length - len(header) - 1
    keep = min(len(response), max(budget - len(pre), budget // 2))
    if len(pre) > budget - keep:
        pre = pre[: budget - keep - 2] + pre[-2:]
    return pre + header + response[:keep] + [special.im_end]


def load_tokenizer():
    """The base model's tokenizer at the pinned revision, with its chat template checked."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    msgs = [{"role": "user", "content": "P"}, {"role": "assistant", "content": "R"}]
    if tokenizer.apply_chat_template(msgs, tokenize=False) != chat_text("P", "R") + "\n":
        raise RuntimeError("the chat template of the tokenizer is not CHAT_FORMAT")
    return tokenizer


def special_ids(tokenizer) -> SpecialIds:
    ids = tokenizer.convert_tokens_to_ids
    (newline,) = tokenizer("\n", add_special_tokens=False)["input_ids"]
    (assistant,) = tokenizer("assistant", add_special_tokens=False)["input_ids"]
    return SpecialIds(ids("<|im_start|>"), ids("<|im_end|>"), assistant, newline, tokenizer.pad_token_id)


def tokenize(tokenizer, texts: Sequence[str], chunk: int = 10_000) -> list[list[int]]:
    """Untruncated token IDs of each text."""
    out = []
    for i in range(0, len(texts), chunk):
        out.extend(tokenizer(list(texts[i : i + chunk]), add_special_tokens=False)["input_ids"])
    return out


# --------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------


def load_backbone(adapter: Path | None = None, cfg: LoraConfig | None = None, device: str | None = None):
    """Qwen in bfloat16 without its LM head; with a trained adapter from ``adapter``, or a fresh
    trainable one from ``cfg`` (initialized from ``cfg.seed``), or none."""
    import torch
    from transformers import AutoModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    elif cfg is not None:
        from peft import LoraConfig as PeftConfig
        from peft import get_peft_model

        torch.manual_seed(cfg.seed)
        peft_cfg = PeftConfig(
            r=cfg.rank,
            lora_alpha=cfg.alpha,
            lora_dropout=cfg.dropout,
            target_modules=list(cfg.target_modules),
        )
        model = get_peft_model(model, peft_cfg)
    return model.to(device)


def collate(seqs: Sequence[Sequence[int]], pad: int):
    """Right-padded ``input_ids``, ``attention_mask`` and the position of each sequence's last token."""
    import torch

    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.full((len(seqs), int(lengths.max())), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.as_tensor(s)
    mask = torch.arange(ids.shape[1])[None] < lengths[:, None]
    return ids, mask.long(), lengths - 1


def pooled(model, seqs: Sequence[Sequence[int]], pad: int):
    """Hidden state at the last token of each sequence, float32, shape ``(len(seqs), DIM)``."""
    import torch

    ids, mask, last = collate(seqs, pad)
    device = next(model.parameters()).device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        hidden = model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
    return hidden[torch.arange(len(seqs), device=device), last.to(device)].float()


class RewardEncoder:
    """Texts -> float16 hidden states at the closing token, the interface of ``E5Encoder``."""

    def __init__(self, encoder: str = "lora", device: str | None = None):
        self.tokenizer = load_tokenizer()
        self.special = special_ids(self.tokenizer)
        self.model = load_backbone(adapter_dir() / "adapter" if encoder == "lora" else None, device=device)
        self.model.eval()
        self.max_length = load_config().max_length

    def __call__(self, texts: list[str]) -> np.ndarray:
        import torch

        seqs = [truncate(ids, self.special, self.max_length) for ids in tokenize(self.tokenizer, texts)]
        with torch.inference_mode():
            return pooled(self.model, seqs, self.special.pad).cpu().numpy().astype(np.float16)


# --------------------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------------------


def split_comparisons() -> pd.DataFrame:
    """Every comparison of the English split (train, dev and test), in a fixed order."""
    from activepref.data import load_comparisons
    from activepref.splits import load_splits

    ids = load_splits().comparisons["comparison_id"].sort_values()
    comps = load_comparisons(columns=["comparison_id", "prompt", *RESPONSE_COLS])
    return comps.set_index("comparison_id").loc[ids].reset_index()


def _spec(encoder: str, comps: pd.DataFrame, cands: pd.DataFrame) -> dict:
    h = hashlib.sha256()
    h.update("\x1f".join(comps["comparison_id"]).encode())
    h.update("\x1e".join(cands["text"]).encode())
    return {
        "encoder": encoder_name(encoder),
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "text_format": TEXT_FORMAT,
        "max_length": load_config().max_length,
        "lora_embedding_version": LORA_EMBEDDING_VERSION,
        "data_revision": REVISION,
        "processing_version": PROCESSING_VERSION,
        "n_comparisons": len(comps),
        "fingerprint": h.hexdigest(),
    }


def prepare_encoder_embeddings(encoder: str, batch_tokens: int = 65_536, shard_size: int = 32_768) -> Path:
    """Encode every candidate of the English split, unless the cache is already there."""
    from activepref import embeddings as E5

    out_dir = embeddings_dir(encoder)
    if E5._is_complete(out_dir, files=("embeddings.npy", "index.parquet", "meta.json")):
        return out_dir
    t0 = time.time()
    comps = split_comparisons()
    cands = candidate_chat_texts(comps)
    spec = _spec(encoder, comps, cands)
    out_dir.mkdir(parents=True, exist_ok=True)
    E5._claim(out_dir, spec)
    encode = RewardEncoder(encoder)
    counts = np.array([len(s) for s in tokenize(encode.tokenizer, cands["text"].tolist())], np.int32)
    truncated = float((counts > encode.max_length).mean())
    print(f"{len(comps):,} comparisons, {len(cands):,} candidates, {truncated:.1%} truncated")
    E5.build(comps, out_dir, encode, counts, shard_size, batch_tokens, cands=cands, dim=DIM)

    import torch

    meta = {
        **spec,
        "readout": "last layer (after the final norm) at the closing <|im_end|>",
        "storage_dtype": "float16",
        "n_candidates": len(cands),
        "share_truncated": truncated,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "seconds": round(time.time() - t0),
    }
    E5._write_atomic(out_dir / "meta.json", lambda tmp: tmp.write_text(json.dumps(meta, indent=2)))
    E5._remove_shards(out_dir)
    (out_dir / "build_spec.json").unlink()
    return out_dir


def load_encoder_embeddings(comparison_ids: Sequence[str], encoder: str) -> np.ndarray:
    """Hidden states of the given comparisons' candidates, ``(n, 4, DIM)`` float32, in the given order."""
    from activepref.embeddings import read_cache

    out_dir = embeddings_dir(encoder)
    if not (out_dir / "meta.json").exists():
        raise FileNotFoundError(
            f"no complete {encoder} cache in {out_dir}: run `uv run encode-lora --encoder {encoder}`"
        )
    return read_cache(out_dir, comparison_ids, DIM)


def main() -> None:
    """``uv run encode-lora``: encode every candidate of the English split with Qwen (+ LoRA)."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--encoder", choices=ENCODERS, default="lora")
    parser.add_argument("--batch-tokens", type=int, default=65_536, help="padded tokens per GPU batch")
    args = parser.parse_args()
    out = prepare_encoder_embeddings(args.encoder, args.batch_tokens)
    print(f"Cache: {out}")
    print(json.dumps(json.loads((out / "meta.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
