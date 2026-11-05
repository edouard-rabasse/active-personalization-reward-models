"""Access to the Community Alignment dataset.

The raw file is one CSV row per *conversation*: up to four turns, each turn a best-of-4 choice.
This module reshapes it into one row per *comparison* (conversation x turn), which is the unit the
choice model, the question pool and the test set are built from, plus one row per annotator.

    from activepref.data import load_comparisons, load_annotators
    comps = load_comparisons(lang="en")
    annotators = load_annotators()

The first call downloads the CSV at a pinned revision to ``data/raw/`` and writes Parquet files to
``data/processed/``; later calls read the Parquet files.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ID = "facebook/community-alignment-dataset"
FILENAME = "community_alignment.csv"
# v1.1 of the dataset. Pinned so that every run, on every machine, reads the same data.
REVISION = "97343c7f6399fcbea430ed0f37c1768281a78d56"
# Bump whenever the output of `to_comparisons` / `to_annotators` changes, so stale caches are rebuilt.
PROCESSING_VERSION = 1

TURNS = ("first", "second", "third", "fourth")
LETTERS = ("a", "b", "c", "d")
RESPONSE_COLS = [f"response_{x}" for x in LETTERS]

CONVERSATION_COLS = [
    "conversation_id",
    "annotator_id",
    "wave",
    "assigned_lang",
    "is_pregenerated_first_prompt",
    "in_balanced_subset",
    "in_balanced_subset_10",
]
ANNOTATOR_COLS = [
    "annotator_id",
    "annotator_country",
    "annotator_age",
    "annotator_gender",
    "annotator_education_level",
    "annotator_political",
    "annotator_ethnicity",
]
BOOL_COLS = ["is_pregenerated_first_prompt", "in_balanced_subset", "in_balanced_subset_10"]


def _turn_cols(turn: str) -> list[str]:
    return [
        f"{turn}_turn_prompt",
        f"{turn}_turn_responses",  # the four responses concatenated as markdown; redundant, dropped
        *[f"{turn}_turn_response_{x}" for x in LETTERS],
        f"{turn}_turn_preferred_response",
        f"{turn}_turn_feedback",
    ]


# Exact header of the pinned CSV; `read_raw` fails loudly if the file does not match it.
EXPECTED_COLUMNS = [
    "conversation_id",
    "annotator_id",
    "wave",
    "assigned_lang",
    "is_pregenerated_first_prompt",
    "annotator_age",
    "annotator_gender",
    "annotator_education_level",
    "annotator_political",
    "annotator_ethnicity",
    "annotator_country",
    *[c for t in TURNS for c in _turn_cols(t)],
    "in_balanced_subset",
    "in_balanced_subset_10",
]


# --------------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------------


def data_dir() -> Path:
    """Root of local data: ``$ACTIVEPREF_DATA_DIR`` if set, else ``<repo>/data``."""
    env = os.environ.get("ACTIVEPREF_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def processed_dir() -> Path:
    return data_dir() / "processed" / f"ca-{REVISION[:8]}-v{PROCESSING_VERSION}"


# --------------------------------------------------------------------------------------------------
# Raw CSV
# --------------------------------------------------------------------------------------------------


def download_raw() -> Path:
    """Download the raw CSV (about 1.9 GB) to ``data/raw/`` and return its path.

    Does nothing if the file of the pinned revision is already there.
    """
    path = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset", revision=REVISION, local_dir=raw_dir())
    return Path(path)


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV, one row per conversation, with every column as a string.

    Responses contain newlines inside quoted fields, so the parser must allow them; and every
    column is read as text so that IDs are never coerced to floats.
    """
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split(",")
    if header != EXPECTED_COLUMNS:
        missing = sorted(set(EXPECTED_COLUMNS) - set(header))
        extra = sorted(set(header) - set(EXPECTED_COLUMNS))
        raise ValueError(f"Unexpected CSV header. Missing: {missing}. Extra: {extra}.")
    table = pacsv.read_csv(
        path,
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(column_types={c: pa.string() for c in header}),
    )
    return table.to_pandas()


# --------------------------------------------------------------------------------------------------
# Reshaping
# --------------------------------------------------------------------------------------------------


def _blank_to_na(s: pd.Series) -> pd.Series:
    return s.where(s.str.strip() != "", pd.NA)


def _to_bool(s: pd.Series) -> pd.Series:
    bad = ~s.isin(["True", "False"])
    if bad.any():
        raise ValueError(f"{s.name}: non-boolean values {s[bad].unique()[:5].tolist()}")
    return s == "True"


def to_comparisons(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per answered turn.

    Columns: ``comparison_id`` (``"<conversation_id>-<turn>"``), ``conversation_id``, ``turn``
    (1-4), ``annotator_id``, ``lang`` (the conversation's assigned language), ``country``, ``wave``,
    the three boolean flags, ``prompt``, ``response_a``..``response_d`` (NA when empty),
    ``n_responses`` (number of non-empty responses, 4 for >99% of rows), ``chosen`` (0-3, index into
    the four responses) and ``feedback`` (free-text explanation, often missing).

    ``prompt`` is the user message of that turn only; for turns 2-4 the earlier turns of the
    conversation are in the rows with the same ``conversation_id`` and a smaller ``turn``.
    """
    base = raw[CONVERSATION_COLS + ["annotator_country"]].rename(
        columns={"assigned_lang": "lang", "annotator_country": "country"}
    )
    base = base.assign(
        wave=base["wave"].astype("int8"),
        **{c: _to_bool(base[c]) for c in BOOL_COLS},
    )

    parts = []
    for i, turn in enumerate(TURNS, start=1):
        cols = {
            f"{turn}_turn_prompt": "prompt",
            **{f"{turn}_turn_response_{x}": f"response_{x}" for x in LETTERS},
            f"{turn}_turn_preferred_response": "preferred",
            f"{turn}_turn_feedback": "feedback",
        }
        part = pd.concat([base, raw[list(cols)].rename(columns=cols)], axis=1)
        part = part[part["preferred"].str.strip() != ""]  # turn not reached in this conversation
        parts.append(part.assign(turn=i))
    comps = pd.concat(parts, ignore_index=True)

    valid = {f"response_{x}": k for k, x in enumerate(LETTERS)}
    bad = ~comps["preferred"].isin(valid)
    if bad.any():
        raise ValueError(f"Unexpected preferred_response values: {comps.loc[bad, 'preferred'].unique()[:5]}")
    comps["chosen"] = comps["preferred"].map(valid).astype("int8")

    for c in ["prompt", "feedback", *RESPONSE_COLS]:
        comps[c] = _blank_to_na(comps[c])
    # A few hundred turns have only 2 or 3 non-empty responses; the chosen one is never empty.
    comps["n_responses"] = comps[RESPONSE_COLS].notna().sum(axis=1).astype("int8")
    chosen_text = comps[RESPONSE_COLS].to_numpy()[range(len(comps)), comps["chosen"].to_numpy()]
    if pd.isna(chosen_text).any():
        raise ValueError(f"{pd.isna(chosen_text).sum()} comparisons point to an empty chosen response.")
    comps["comparison_id"] = comps["conversation_id"] + "-" + comps["turn"].astype(str)
    comps["turn"] = comps["turn"].astype("int8")
    for c in ["lang", "country"]:
        comps[c] = comps[c].astype("category")

    if comps["comparison_id"].duplicated().any():
        raise ValueError("Duplicate (conversation_id, turn) pairs in the raw data.")

    ordered = [
        "comparison_id",
        "conversation_id",
        "turn",
        "annotator_id",
        "lang",
        "country",
        "wave",
        *BOOL_COLS,
        "prompt",
        *RESPONSE_COLS,
        "n_responses",
        "chosen",
        "feedback",
    ]
    return comps[ordered].sort_values(["annotator_id", "conversation_id", "turn"], ignore_index=True)


def _mode(s: pd.Series):
    m = s.mode()  # drops NA; sorted, so ties resolve to the alphabetically first value
    return m.iloc[0] if len(m) else pd.NA


def to_annotators(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per annotator with their self-reported demographics (missing answers are NA).

    Demographics are repeated on every conversation and are not always identical: some annotators
    leave a field blank in some conversations, and a few (11 in v1.1, never for country) give
    conflicting answers. Each field takes its most frequent non-missing value, and
    ``demographics_inconsistent`` flags the conflicting annotators so they can be excluded from
    demographic breakdowns.
    """
    fields = ANNOTATOR_COLS[1:]
    ann = raw[ANNOTATOR_COLS].assign(**{c: _blank_to_na(raw[c]) for c in fields})
    g = ann.groupby("annotator_id", sort=True)
    out = g[fields].agg(_mode)
    out["demographics_inconsistent"] = g[fields].nunique().gt(1).any(axis=1)
    out = out.reset_index()
    out.columns = [c.removeprefix("annotator_") if c != "annotator_id" else c for c in out.columns]
    return out.astype({c.removeprefix("annotator_"): "category" for c in fields})


# --------------------------------------------------------------------------------------------------
# Cached access
# --------------------------------------------------------------------------------------------------


def prepare(force: bool = False) -> Path:
    """Download and convert the dataset if the Parquet cache is missing. Returns the cache dir."""
    out = processed_dir()
    if not force and (out / "comparisons.parquet").exists() and (out / "annotators.parquet").exists():
        return out
    raw = read_raw(download_raw())
    out.mkdir(parents=True, exist_ok=True)
    to_annotators(raw).to_parquet(out / "annotators.parquet", index=False)
    to_comparisons(raw).to_parquet(out / "comparisons.parquet", index=False)
    return out


def load_comparisons(lang: str | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """All comparisons, or only those whose conversation was assigned language ``lang``.

    ``lang`` is one of ``"en"``, ``"fr"``, ``"it"``, ``"pt"``, ``"hi"``. Pass ``columns`` to skip
    loading the response texts when only metadata is needed.
    """
    filters = [("lang", "==", lang)] if lang else None
    return pq.read_table(prepare() / "comparisons.parquet", columns=columns, filters=filters).to_pandas()


def load_annotators() -> pd.DataFrame:
    return pd.read_parquet(prepare() / "annotators.parquet")


# --------------------------------------------------------------------------------------------------
# CLI: `uv run prepare-data`
# --------------------------------------------------------------------------------------------------


def summarize(comps: pd.DataFrame) -> str:
    per_ann = comps.groupby("annotator_id").size()
    lines = [
        (
            f"{len(comps):,} comparisons, {comps['conversation_id'].nunique():,} conversations, "
            f"{per_ann.size:,} annotators (median {per_ann.median():.0f} comparisons each)"
        ),
        "",
        "lang  comparisons  annotators  annotators with >=60",
    ]
    for lang, g in comps.groupby("lang", observed=True):
        n = g.groupby("annotator_id").size()
        lines.append(f"{lang:<4}  {len(g):>11,}  {n.size:>10,}  {(n >= 60).sum():>20,}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Community Alignment and build the Parquet cache.")
    parser.add_argument("--force", action="store_true", help="rebuild the cache even if it exists")
    args = parser.parse_args()
    out = prepare(force=args.force)
    print(f"Cache: {out}\n")
    print(summarize(load_comparisons(columns=["conversation_id", "annotator_id", "lang"])))


if __name__ == "__main__":
    main()
