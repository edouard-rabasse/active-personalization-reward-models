"""Embedding cache tests with a fake encoder and tokenizer (no model download)."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from activepref import embeddings as M

DIM = M.DIM


def fake_encode(texts: list[str]) -> np.ndarray:
    """A deterministic unit vector per text."""
    out = []
    for t in texts:
        seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "big")
        v = np.random.default_rng(seed).standard_normal(DIM)
        out.append(v / np.linalg.norm(v))
    return np.array(out, dtype=np.float16)


def fake_tokenizer(texts):
    return {"input_ids": [[0, *t.split(), 2] for t in texts]}


@pytest.fixture
def comps():
    return pd.DataFrame(
        {
            "comparison_id": ["c1-1", "c1-2", "c2-1"],
            "prompt": pd.array(["hello there", None, "why"], dtype="string"),
            "response_a": pd.array(["a1", "a2", "a3 is long"], dtype="string"),
            "response_b": pd.array(["b1", "b2", "b3"], dtype="string"),
            "response_c": pd.array(["c1", None, "c3"], dtype="string"),
            "response_d": pd.array(["d1", None, "d3"], dtype="string"),
        }
    )


def test_candidate_texts(comps):
    c = M.candidate_texts(comps)
    assert len(c) == 10  # 12 slots minus 2 missing responses
    assert c[["row", "cand"]].values.tolist()[:4] == [[0, 0], [0, 1], [0, 2], [0, 3]]
    assert c["text"].iloc[0] == "query: hello there a1"
    assert c.loc[(c["row"] == 1) & (c["cand"] == 1), "text"].item() == "query:  b2"  # missing prompt
    assert not ((c["row"] == 1) & (c["cand"] >= 2)).any()


def test_token_counts(comps):
    texts = M.candidate_texts(comps)["text"].tolist()
    counts = M.token_counts(fake_tokenizer, texts, chunk=3)
    assert counts.tolist() == [len(t.split()) + 2 for t in texts]


def test_batches_cover_everything_once():
    lengths = np.array([600, 512, 300, 300, 10, 10, 10, 5])
    sl = M._batches(lengths, batch_tokens=1024)
    covered = np.concatenate([np.arange(len(lengths))[s] for s in sl])
    assert covered.tolist() == list(range(len(lengths)))
    assert sl[0] == slice(0, 2)  # 1024 // 512, longer texts are truncated to 512


def _build(comps, out_dir, encode=fake_encode, shard_size=3):
    texts = M.candidate_texts(comps)["text"].tolist()
    counts = M.token_counts(fake_tokenizer, texts)
    M.build(comps, out_dir, encode, counts, shard_size=shard_size, batch_tokens=8, log=lambda _: None)


def _finish(out_dir):
    """What prepare_embeddings does after build: token counts, meta.json, then drop the shards."""
    pd.DataFrame({"comparison_id": [], "n_tokens": []}).to_parquet(out_dir / "token_counts.parquet")
    (out_dir / "meta.json").write_text(json.dumps({}))
    M._remove_shards(out_dir)


def _cache(comps, out_dir):
    _build(comps, out_dir)
    _finish(out_dir)


def test_build_aligns_rows_and_candidates(comps, tmp_path):
    _build(comps, tmp_path)
    assert (tmp_path / "shards-3").exists()  # kept until meta.json is written
    _finish(tmp_path)
    E = np.load(tmp_path / "embeddings.npy")
    assert E.shape == (3, 4, DIM) and E.dtype == np.float16
    for row, cand, text in M.candidate_texts(comps).itertuples(index=False):
        np.testing.assert_array_equal(E[row, cand], fake_encode([text])[0])
    assert np.isnan(E[1, 2:]).all() and not np.isnan(E[[0, 2]]).any()
    assert not (tmp_path / "shards-3").exists()


def test_build_resumes_after_interruption(comps, tmp_path):
    seen = []

    def failing(texts):  # dies during the second shard
        if len(seen) + len(texts) > 4:
            raise RuntimeError("interrupted")
        seen.extend(texts)
        return fake_encode(texts)

    with pytest.raises(RuntimeError):
        _build(comps, tmp_path / "run", encode=failing)
    done = sorted(p.name for p in (tmp_path / "run" / "shards-3").glob("*.npy"))
    assert done == ["00000.npy"] and not (tmp_path / "run" / "embeddings.npy").exists()

    encoded = []

    def counting(texts):
        encoded.extend(texts)
        return fake_encode(texts)

    _build(comps, tmp_path / "run", encode=counting)
    assert len(encoded) == 10 - 3 * len(done)  # finished shards are not recomputed
    _build(comps, tmp_path / "ref")
    np.testing.assert_array_equal(
        np.load(tmp_path / "run" / "embeddings.npy"), np.load(tmp_path / "ref" / "embeddings.npy")
    )


def test_load_embeddings_follows_requested_order(comps, tmp_path):
    _cache(comps, tmp_path)
    E = M.load_embeddings(["c2-1", "c1-1"], out_dir=tmp_path)
    full = np.load(tmp_path / "embeddings.npy")
    assert E.dtype == np.float32
    np.testing.assert_array_equal(E, full[[2, 0]].astype(np.float32))
    with pytest.raises(KeyError):
        M.load_embeddings(["nope"], out_dir=tmp_path)


def test_load_requires_complete_cache(tmp_path):
    with pytest.raises(FileNotFoundError):
        M.load_embeddings(["c1-1"], out_dir=tmp_path)


def test_missing_default_cache_is_downloaded(comps, tmp_path, monkeypatch):
    import shutil

    import huggingface_hub

    _cache(comps, tmp_path / "built")
    monkeypatch.setenv("ACTIVEPREF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(M, "HUB_REVISION", "abc123")
    calls = []

    def fake_snapshot(repo_id, repo_type, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision, allow_patterns))
        shutil.copytree(tmp_path / "built", M.embeddings_dir(), dirs_exist_ok=True)  # what the Hub writes

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    E = M.load_embeddings(["c1-1"])
    assert calls == [
        (
            M.HUB_REPO,
            "abc123",
            [f"{M.embeddings_dir().relative_to(tmp_path / 'data' / 'processed').as_posix()}/*"],
        )
    ]
    assert E.shape == (1, 4, DIM)
    M.load_embeddings(["c1-1"])
    assert len(calls) == 1  # cached locally from now on


def test_no_published_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIVEPREF_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(M, "HUB_REVISION", None)
    with pytest.raises(RuntimeError):
        M.load_embeddings(["c1-1"])


def test_interrupted_download_is_resumed(comps, tmp_path, monkeypatch):
    import shutil

    import huggingface_hub

    _cache(comps, tmp_path / "built")
    monkeypatch.setenv("ACTIVEPREF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(M, "HUB_REVISION", "abc123")
    M.embeddings_dir().mkdir(parents=True)
    shutil.copy(tmp_path / "built" / "meta.json", M.embeddings_dir())  # metadata arrived, array did not
    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs)
        shutil.copytree(tmp_path / "built", M.embeddings_dir(), dirs_exist_ok=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: fake_snapshot(**k))
    assert M.load_embeddings(["c1-1"]).shape == (1, 4, DIM)
    assert len(calls) == 1


def test_corrupt_cache_is_rejected(comps, tmp_path):
    _cache(comps, tmp_path)
    np.save(tmp_path / "embeddings.npy", np.zeros((2, 4, DIM), np.float16))  # wrong number of rows
    with pytest.raises(ValueError, match="corrupt"):
        M.load_embeddings(["c1-1"], out_dir=tmp_path)


def test_spec_fingerprints_the_inputs(comps):
    spec = M.build_spec(comps, M.candidate_texts(comps), None)
    changed = comps.copy()
    changed.loc[0, "response_a"] = "other"
    assert M.build_spec(changed, M.candidate_texts(changed), None)["fingerprint"] != spec["fingerprint"]
    assert M.build_spec(comps, M.candidate_texts(comps), 3)["limit"] == 3


def test_partial_build_with_other_inputs_is_refused(comps, tmp_path):
    spec = M.build_spec(comps, M.candidate_texts(comps), None)
    M._claim(tmp_path, spec)
    M._claim(tmp_path, spec)  # same build: resuming is fine
    with pytest.raises(ValueError, match="fingerprint"):
        M._claim(tmp_path, {**spec, "fingerprint": "0"})


def test_finished_cache_with_other_limit_is_refused(comps, tmp_path):
    spec = M.build_spec(comps, M.candidate_texts(comps), 3)
    (tmp_path / "meta.json").write_text(json.dumps({k: spec[k] for k in M.CHECKED_KEYS}))
    M._check_finished(tmp_path, spec)
    with pytest.raises(ValueError, match="limit"):
        M._check_finished(tmp_path, {**spec, "limit": 10})
