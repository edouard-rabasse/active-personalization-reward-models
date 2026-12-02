"""Frozen ``multilingual-e5-large`` embeddings of every (prompt, response) candidate.

    from activepref.embeddings import load_embeddings
    E = load_embeddings(comps["comparison_id"])  # (n, 4, 1024) float32, NaN where a candidate is missing

``uv run embed`` computes them once for all 233k comparisons (every language, so R2 reuses them); it
takes about an hour on a GPU. Without a GPU, the first ``load_embeddings`` call downloads the published
cache from the Hugging Face Hub at a pinned revision (or run ``uv run embed --download``).

Input text, one per candidate: ``"query: " + prompt + " " + response``.

- ``prompt`` is the current turn's message only, without the earlier turns: their chosen responses
  would reveal answers the replay has not asked for yet.
- ``query:`` is the prefix the model card recommends when the embeddings are used as features.
- A single space joins the two fields, as in E5's own evaluation code for multi-field inputs
  (microsoft/unilm, ``e5/mteb_beir_eval.py``). The XLM-R tokenizer drops newlines, so ``"\\n\\n"``
  would not mark the boundary anyway.
- Texts longer than 512 tokens are cut on the right, i.e. at the end of the response (2.2% of the
  English candidates). ``load_token_counts`` gives the untruncated lengths.

Pooling follows the model card: mean over non-padding tokens (special tokens included), then L2
normalization, both in float32. Embeddings are stored as float16.

Resuming: candidates are encoded longest first, in shards written atomically. An interrupted run picks
up at the first missing shard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from activepref.data import (
    PROCESSING_VERSION,
    RESPONSE_COLS,
    REVISION,
    data_dir,
    load_comparisons,
    processed_dir,
)

MODEL = "intfloat/multilingual-e5-large"
MODEL_REVISION = "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"
PREFIX = "query: "
MAX_LENGTH = 512
DIM = 1024
N_CANDIDATES = len(RESPONSE_COLS)
# Bump whenever the text format, the pooling or the storage changes, so stale caches get rebuilt.
EMBEDDING_VERSION = 1

# Published copy of the cache (CC BY 4.0, like the source dataset). The repo mirrors the layout under
# data/processed/. Update the revision whenever a new cache version is uploaded.
HUB_REPO = "edouard-rabasse/community-alignment-e5-embeddings"
HUB_REVISION: str | None = "3a78b49f00273402a2f24a5bd801241176264438"

Encoder = Callable[[list[str]], np.ndarray]  # texts -> (len(texts), DIM) array

CACHE_FILES = ("embeddings.npy", "index.parquet", "token_counts.parquet", "meta.json")
TEXT_FORMAT = f"{PREFIX!r} + prompt + ' ' + response (current turn only)"
# Fields of meta.json that must match the requested build for a finished cache to be reused.
CHECKED_KEYS = (
    "model_revision",
    "text_format",
    "embedding_version",
    "data_revision",
    "processing_version",
    "limit",
    "n_comparisons",
)


def embeddings_dir() -> Path:
    """Cache dir, inside the data cache so that it is tied to the data revision as well."""
    return processed_dir() / f"e5-{MODEL_REVISION[:8]}-v{EMBEDDING_VERSION}"


# --------------------------------------------------------------------------------------------------
# Texts and token counts
# --------------------------------------------------------------------------------------------------


def candidate_texts(comps: pd.DataFrame) -> pd.DataFrame:
    """One row per non-empty candidate, sorted by (``row``, ``cand``).

    Columns: ``row`` (position in ``comps``), ``cand`` (0-3, index into ``response_a..d``), ``text``.
    """
    prompt = comps["prompt"].fillna("").to_numpy(dtype=object)
    parts = []
    for j, col in enumerate(RESPONSE_COLS):
        rows = np.flatnonzero(comps[col].notna().to_numpy())
        responses = comps[col].to_numpy(dtype=object)[rows]
        text = [f"{PREFIX}{p} {r}" for p, r in zip(prompt[rows], responses, strict=True)]
        parts.append(pd.DataFrame({"row": rows, "cand": j, "text": text}))
    out = pd.concat(parts, ignore_index=True).sort_values(["row", "cand"], ignore_index=True)
    out["cand"] = out["cand"].astype("int8")
    return out


def token_counts(tokenizer, texts: Sequence[str], chunk: int = 20_000) -> np.ndarray:
    """Untruncated number of tokens of each text, special tokens included."""
    counts = [
        [len(ids) for ids in tokenizer(list(texts[i : i + chunk]))["input_ids"]]
        for i in range(0, len(texts), chunk)
    ]
    return np.concatenate(counts).astype(np.int32) if counts else np.zeros(0, np.int32)


# --------------------------------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------------------------------


class E5Encoder:
    """``multilingual-e5-large`` at the pinned revision: texts -> L2-normalized float16 embeddings."""

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=MODEL_REVISION, dtype=dtype)
        self.model.to(self.device).eval()

    def __call__(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        batch = self.tokenizer(
            texts, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return pooled.cpu().numpy().astype(np.float16)


# --------------------------------------------------------------------------------------------------
# Build the cache
# --------------------------------------------------------------------------------------------------


def _batches(lengths: np.ndarray, batch_tokens: int) -> list[slice]:
    """Consecutive slices of length-sorted (descending) texts, each about ``batch_tokens`` padded tokens."""
    out, i = [], 0
    while i < len(lengths):
        size = max(1, batch_tokens // int(min(lengths[i], MAX_LENGTH)))
        out.append(slice(i, i + size))
        i += size
    return out


def _save_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def _is_complete(out_dir: Path, files: Sequence[str] = CACHE_FILES) -> bool:
    return all((out_dir / f).exists() for f in files)


def build_spec(comps: pd.DataFrame, cands: pd.DataFrame, limit: int | None) -> dict:
    """What a build depends on, with a fingerprint of the exact ordered inputs."""
    h = hashlib.sha256()
    h.update("\x1f".join(comps["comparison_id"]).encode())
    h.update(np.ascontiguousarray(cands[["row", "cand"]].to_numpy(np.int64)).tobytes())
    h.update("\x1e".join(cands["text"]).encode())
    return {
        "model_revision": MODEL_REVISION,
        "text_format": TEXT_FORMAT,
        "embedding_version": EMBEDDING_VERSION,
        "data_revision": REVISION,
        "processing_version": PROCESSING_VERSION,
        "limit": limit,
        "n_comparisons": len(comps),
        "fingerprint": h.hexdigest(),
    }


def _claim(out_dir: Path, spec: dict) -> None:
    """Record the spec of a new build, or check that a partial build in ``out_dir`` has the same one."""
    path = out_dir / "build_spec.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != spec:
            diff = sorted(k for k in spec.keys() | old.keys() if old.get(k) != spec.get(k))
            raise ValueError(
                f"{out_dir} holds a partial build with a different configuration ({', '.join(diff)}): "
                "delete it or use another --out"
            )
        return
    _write_atomic(path, lambda tmp: tmp.write_text(json.dumps(spec, indent=2)))


def _check_finished(out_dir: Path, spec: dict) -> None:
    meta = json.loads((out_dir / "meta.json").read_text())
    diff = [k for k in CHECKED_KEYS if meta.get(k) != spec[k]]
    if diff:
        raise ValueError(
            f"{out_dir} holds a finished cache built with a different configuration ({', '.join(diff)}): "
            "delete it or use another --out"
        )


def _remove_shards(out_dir: Path) -> None:
    for shard_dir in out_dir.glob("shards-*"):
        for path in shard_dir.iterdir():
            path.unlink()
        shard_dir.rmdir()


def build(
    comps: pd.DataFrame,
    out_dir: Path,
    encode: Encoder,
    counts: np.ndarray,
    shard_size: int = 32_768,
    batch_tokens: int = 65_536,
    log: Callable[[str], None] = print,
    cands: pd.DataFrame | None = None,
    dim: int = DIM,
) -> None:
    """Encode every candidate of ``comps`` and write the cache to ``out_dir``.

    ``cands`` lists the candidates in the format of ``candidate_texts`` (the default): ``row``,
    ``cand`` and ``text``, the input of ``encode``, which returns ``dim`` values per text. ``counts``
    holds the untruncated token count of each candidate, in the order of ``cands``. Writes
    ``embeddings.npy`` of shape ``(len(comps), 4, dim)`` with NaN for
    missing candidates and rows in the order of ``comps``, and ``index.parquet`` with the matching
    ``comparison_id``. Shards are kept: the caller writes ``meta.json``, which marks the cache as
    complete, then removes them. Shards are trusted to come from the same inputs, which the caller
    guarantees with ``build_spec``.
    """
    cands = candidate_texts(comps) if cands is None else cands
    if len(counts) != len(cands):
        raise ValueError(f"{len(counts)} token counts for {len(cands)} candidates")
    order = np.argsort(-counts, kind="stable")  # longest first: an out-of-memory error shows up at once
    texts = cands["text"].to_numpy()[order]
    lengths = counts[order]

    shard_dir = out_dir / f"shards-{shard_size}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    starts = range(0, len(cands), shard_size)
    t0 = time.time()
    for k, start in enumerate(starts):
        path = shard_dir / f"{k:05d}.npy"
        if path.exists():
            continue
        stop = min(start + shard_size, len(cands))
        sl = _batches(lengths[start:stop], batch_tokens)
        emb = np.concatenate([encode(list(texts[start:stop][s])) for s in sl])
        _save_atomic(path, emb)
        log(f"shard {k + 1}/{len(starts)} done ({time.time() - t0:.0f}s)")

    E = np.lib.format.open_memmap(
        out_dir / "embeddings.tmp.npy", mode="w+", dtype=np.float16, shape=(len(comps), N_CANDIDATES, dim)
    )
    E[:] = np.nan
    rows, cand = cands["row"].to_numpy()[order], cands["cand"].to_numpy()[order]
    for k, start in enumerate(starts):
        emb = np.load(shard_dir / f"{k:05d}.npy")
        expected = (min(shard_size, len(cands) - start), dim)
        if emb.shape != expected:
            raise ValueError(f"shard {k} has shape {emb.shape}, expected {expected}")
        E[rows[start : start + len(emb)], cand[start : start + len(emb)]] = emb
    E.flush()
    del E
    os.replace(out_dir / "embeddings.tmp.npy", out_dir / "embeddings.npy")
    _write_atomic(
        out_dir / "index.parquet", lambda tmp: comps[["comparison_id"]].to_parquet(tmp, index=False)
    )


def prepare_embeddings(
    out_dir: Path | None = None,
    limit: int | None = None,
    shard_size: int = 32_768,
    batch_tokens: int = 65_536,
) -> Path:
    """Compute the cache unless a finished one with the same configuration is there. Returns its dir.

    ``limit`` keeps only the first ``limit`` comparisons (smoke test); use it with a separate
    ``out_dir``. An interrupted build resumes only if its inputs and configuration are unchanged;
    otherwise this raises instead of mixing two builds.
    """
    out_dir = out_dir or embeddings_dir()
    if limit is not None and out_dir == embeddings_dir():
        raise ValueError("a partial run (limit) must not write to the main cache: pass out_dir")
    t0 = time.time()
    comps = load_comparisons(columns=["comparison_id", "prompt", *RESPONSE_COLS])
    if limit is not None:
        comps = comps.iloc[:limit].reset_index(drop=True)
    cands = candidate_texts(comps)
    spec = build_spec(comps, cands, limit)
    if _is_complete(out_dir):
        _check_finished(out_dir, spec)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _claim(out_dir, spec)

    encoder = E5Encoder()
    counts_path = out_dir / "token_counts.parquet"
    if counts_path.exists():
        tc = pd.read_parquet(counts_path)
    else:
        prompts = (PREFIX + comps["prompt"].fillna("")).tolist()
        n_prompt = token_counts(encoder.tokenizer, prompts) - 2  # the bare prompt part, without <s> </s>
        tc = pd.DataFrame(
            {
                "comparison_id": comps["comparison_id"].to_numpy()[cands["row"]],
                "cand": cands["cand"],
                "n_tokens": token_counts(encoder.tokenizer, cands["text"].tolist()),
                "n_prompt_tokens": n_prompt[cands["row"]],
            }
        )
        _write_atomic(counts_path, lambda tmp: tc.to_parquet(tmp, index=False))
    print(
        f"{len(comps):,} comparisons, {len(tc):,} candidates, {(tc['n_tokens'] > MAX_LENGTH).mean():.1%} truncated"
    )

    build(comps, out_dir, encoder, tc["n_tokens"].to_numpy(), shard_size, batch_tokens)

    import torch
    import transformers

    meta = {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "text_format": TEXT_FORMAT,
        "max_length": MAX_LENGTH,
        "truncation": "right",
        "pooling": "mean over attention mask, then L2 (float32)",
        "storage_dtype": "float16",
        "embedding_version": EMBEDDING_VERSION,
        "data_revision": REVISION,
        "processing_version": PROCESSING_VERSION,
        "n_comparisons": len(comps),
        "n_candidates": len(tc),
        "limit": limit,
        "device": torch.cuda.get_device_name() if encoder.device.startswith("cuda") else encoder.device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "seconds": round(time.time() - t0),
    }
    _write_atomic(out_dir / "meta.json", lambda tmp: tmp.write_text(json.dumps(meta, indent=2)))
    _remove_shards(out_dir)
    (out_dir / "build_spec.json").unlink()
    return out_dir


# --------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------


def download_embeddings() -> Path:
    """Download the published cache into ``embeddings_dir()`` and return it.

    Only the files of the current data and embedding versions are fetched.
    """
    if HUB_REVISION is None:
        raise RuntimeError("no published embedding cache yet: run `uv run embed` on a machine with a GPU")
    from huggingface_hub import snapshot_download

    root = data_dir() / "processed"
    rel = embeddings_dir().relative_to(root).as_posix()
    # Each file is moved into place only once fully downloaded; an interrupted download leaves some
    # files missing, so the cache counts as complete only when all of them are there.
    snapshot_download(
        HUB_REPO, repo_type="dataset", revision=HUB_REVISION, local_dir=root, allow_patterns=[f"{rel}/*"]
    )
    if not _is_complete(embeddings_dir()):
        raise FileNotFoundError(
            f"{HUB_REPO}@{HUB_REVISION} lacks files under {rel}/: the published cache is stale"
        )
    return embeddings_dir()


def _complete_dir(out_dir: Path | None) -> Path:
    """The cache dir, downloading the published cache if the default one is missing or incomplete."""
    if out_dir is None and not _is_complete(embeddings_dir()):
        return download_embeddings()
    out_dir = out_dir or embeddings_dir()
    if not _is_complete(out_dir):
        raise FileNotFoundError(f"no complete embedding cache in {out_dir}: run `uv run embed`")
    return out_dir


def load_embeddings(comparison_ids: Sequence[str], out_dir: Path | None = None) -> np.ndarray:
    """Embeddings of the given comparisons, shape ``(n, 4, DIM)``, float32, in the given order.

    Missing candidates are NaN; build the mask with ``~np.isnan(E[..., 0])``.
    """
    return read_cache(_complete_dir(out_dir), comparison_ids, DIM)


def read_cache(out_dir: Path, comparison_ids: Sequence[str], dim: int) -> np.ndarray:
    """The rows of a finished cache (``embeddings.npy`` and ``index.parquet``) for the given IDs."""
    index = pd.Index(pd.read_parquet(out_dir / "index.parquet")["comparison_id"])
    E = np.load(out_dir / "embeddings.npy", mmap_mode="r")
    if not index.is_unique or E.shape != (len(index), N_CANDIDATES, dim) or E.dtype != np.float16:
        raise ValueError(f"corrupt embedding cache in {out_dir}: delete it and rebuild or re-download")
    pos = index.get_indexer(pd.Index(comparison_ids))
    if (pos < 0).any():
        raise KeyError(f"{(pos < 0).sum()} comparison_id(s) not in the embedding cache")
    return E[pos].astype(np.float32)


def load_token_counts(out_dir: Path | None = None) -> pd.DataFrame:
    """One row per candidate: ``comparison_id``, ``cand``, ``n_tokens`` (untruncated, special tokens
    included) and ``n_prompt_tokens``. A candidate was truncated when ``n_tokens > MAX_LENGTH``."""
    return pd.read_parquet(_complete_dir(out_dir) / "token_counts.parquet")


# --------------------------------------------------------------------------------------------------
# CLI: `uv run embed`
# --------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed every candidate with frozen multilingual-e5-large.")
    parser.add_argument("--out", type=Path, default=None, help="cache dir (default: inside the data cache)")
    parser.add_argument("--limit", type=int, default=None, help="first N comparisons only (needs --out)")
    parser.add_argument("--shard-size", type=int, default=32_768)
    parser.add_argument("--batch-tokens", type=int, default=65_536, help="padded tokens per GPU batch")
    parser.add_argument(
        "--download", action="store_true", help="fetch the published cache from the Hub instead of computing"
    )
    args = parser.parse_args()
    if args.download:
        out = download_embeddings()
    else:
        out = prepare_embeddings(args.out, args.limit, args.shard_size, args.batch_tokens)
    print(f"Cache: {out}")
    print(json.dumps(json.loads((out / "meta.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
