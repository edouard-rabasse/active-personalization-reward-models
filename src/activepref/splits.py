"""Train / dev / test split of the English annotators (or of another language, for R2).

    from activepref.splits import load_splits
    annotators, comparisons = load_splits()

``ACTIVEPREF_LANG=fr uv run ...`` runs any command on the French split instead (R2); its outputs go
to folders suffixed ``_fr`` (``lang_suffix``).

Two levels, both computed on the fly from the data and ``configs/splits.toml`` (no files to share):

1. **Annotators** go to one group: ``train`` fits the shared model (A and the train users' weights),
   ``dev`` users are never seen by the shared model and are used to debug selection and check the
   prior, ``test`` users are used once, for the final results.
2. **Comparisons** of dev and test users go to their ``pool`` (questions we may ask) or their ``test``
   set (questions we grade on). The unit of this split is the *conversation*: all turns of one
   conversation land on the same side, so no conversation is split between pool and test.

No leakage between groups: a conversation belongs to one annotator, and each annotator is in exactly
one group. Comparisons with fewer than four non-empty responses are dropped everywhere, so chance
accuracy is exactly 25%.

Every random choice is a hash of the seed and an ID, never a shuffle of a list. An annotator's group
therefore depends only on their own ID, and their pool/test split only on their own conversations:
the result does not depend on row order or on which other annotators are in the data.
"""

from __future__ import annotations

import hashlib
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from activepref.data import load_comparisons

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "splits.toml"
GROUPS = ("train", "dev", "test")
ROLES = ("pool", "test")
COMPARISON_COLS = ["comparison_id", "conversation_id", "annotator_id", "lang", "country", "n_responses"]
PRIMARY_LANG = "en"
LANG_ENV = "ACTIVEPREF_LANG"


@dataclass(frozen=True)
class SplitConfig:
    seed: int
    lang: str = "en"
    train: float = 0.7
    dev: float = 0.1
    test: float = 0.2
    min_per_side: int = 30

    def __post_init__(self):
        if not np.isclose(self.train + self.dev + self.test, 1.0):
            raise ValueError(f"train + dev + test must be 1, got {self.train + self.dev + self.test}")


def load_config(path: str | Path = CONFIG_PATH) -> SplitConfig:
    """The split config; ``$ACTIVEPREF_LANG`` overrides its language (R2 reruns the pipeline per
    language with everything else unchanged)."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    if lang := os.environ.get(LANG_ENV):
        raw["lang"] = lang
    return SplitConfig(**raw)


def lang_suffix(lang: str | None = None) -> str:
    """``""`` for the primary analysis, else ``"_<lang>"``: every output folder of a run (shared model,
    selection results, LoRA adapter and caches) takes this suffix, so the languages never mix."""
    lang = lang or load_config().lang
    return "" if lang == PRIMARY_LANG else f"_{lang}"


class Splits(NamedTuple):
    annotators: pd.DataFrame
    comparisons: pd.DataFrame


def _uniform(seed: int, salt: str, *ids: pd.Series) -> np.ndarray:
    """A number in [0, 1) per row, fixed by the seed and the row's IDs (stable across machines)."""
    keys = pd.Series(f"{seed}:{salt}", index=ids[0].index)
    for s in ids:
        keys = keys + ":" + s.astype(str)
    digests = [hashlib.sha256(k.encode()).digest()[:8] for k in keys]
    return np.array([int.from_bytes(d, "big") for d in digests], dtype=np.float64) / 2.0**64


def assign_groups(annotator_ids: pd.Series, cfg: SplitConfig) -> pd.Series:
    """``train`` / ``dev`` / ``test`` for each annotator, from a hash of the seed and their ID.

    The hash ignores country, so every country is split in the same proportions up to sampling
    noise (stratified in expectation, not exactly).
    """
    u = _uniform(cfg.seed, "group", annotator_ids)
    group = np.where(u < cfg.train, "train", np.where(u < cfg.train + cfg.dev, "dev", "test"))
    return pd.Series(pd.Categorical(group, categories=GROUPS), index=annotator_ids.index, name="group")


def assign_roles(comps: pd.DataFrame, cfg: SplitConfig) -> pd.Series:
    """``pool`` / ``test`` for each comparison, splitting each annotator's conversations in two.

    Each annotator's conversations are put in a random order (a hash of the seed, the annotator and
    the conversation), and the pool takes conversations in that order until it holds at least half
    of the annotator's comparisons; the rest are the test set.
    """
    conv = comps.groupby(["annotator_id", "conversation_id"], sort=True).size().rename("n").reset_index()
    conv["key"] = _uniform(cfg.seed, "pool", conv["annotator_id"], conv["conversation_id"])
    conv = conv.sort_values(["annotator_id", "key", "conversation_id"], ignore_index=True)
    before = conv.groupby("annotator_id")["n"].cumsum() - conv["n"]  # comparisons already in the pool
    total = conv.groupby("annotator_id")["n"].transform("sum")
    conv["role"] = np.where(before < total / 2, "pool", "test")
    role = comps[["conversation_id"]].merge(conv[["conversation_id", "role"]], how="left")["role"]
    return pd.Series(pd.Categorical(role, categories=ROLES), index=comps.index, name="role")


def make_splits(comps: pd.DataFrame, cfg: SplitConfig | None = None) -> Splits:
    """Split the comparisons returned by ``load_comparisons`` (any language; others are dropped).

    Returns ``Splits(annotators, comparisons)``:

    - ``annotators``: one row per annotator with at least one usable comparison. Columns
      ``annotator_id``, ``country``, ``group``, ``n_comparisons``, ``n_pool``, ``n_test`` (0 for
      train users) and ``eligible`` (dev or test user with at least ``min_per_side`` comparisons on
      each side; always False for train users). Ineligible users are kept, so the threshold can be
      changed without redoing the split.
    - ``comparisons``: one row per usable comparison, of every group. Columns ``comparison_id``,
      ``conversation_id``, ``annotator_id``, ``group`` and ``role`` (``pool`` / ``test`` for dev and
      test users, missing for train users). Join it to ``load_comparisons()`` on ``comparison_id``.

    "Usable" means in ``cfg.lang`` and with four non-empty responses.
    """
    cfg = cfg or load_config()
    usable = comps[(comps["lang"] == cfg.lang) & (comps["n_responses"] == 4)]
    out = usable[["comparison_id", "conversation_id", "annotator_id"]].copy()
    out = out.sort_values("comparison_id", ignore_index=True)

    ann = (
        usable.groupby("annotator_id", sort=True)
        .agg(country=("country", "first"), n_comparisons=("comparison_id", "size"))
        .reset_index()
    )
    ann["country"] = ann["country"].astype(str)
    ann["group"] = assign_groups(ann["annotator_id"], cfg)

    out = out.merge(ann[["annotator_id", "group"]], on="annotator_id", how="left")
    held_out = out["group"] != "train"
    out["role"] = pd.Categorical([pd.NA] * len(out), categories=ROLES)
    out.loc[held_out, "role"] = assign_roles(out[held_out], cfg)

    counts = pd.crosstab(out["annotator_id"], out["role"]).reindex(columns=list(ROLES), fill_value=0)
    ann = ann.merge(counts.rename(columns=lambda r: f"n_{r}"), on="annotator_id", how="left")
    ann[["n_pool", "n_test"]] = ann[["n_pool", "n_test"]].fillna(0).astype("int64")
    ann["eligible"] = (
        (ann["group"] != "train") & (ann["n_pool"] >= cfg.min_per_side) & (ann["n_test"] >= cfg.min_per_side)
    )
    ann = ann[["annotator_id", "country", "group", "n_comparisons", "n_pool", "n_test", "eligible"]]
    return Splits(ann, out[["comparison_id", "conversation_id", "annotator_id", "group", "role"]])


def load_splits(cfg: SplitConfig | None = None) -> Splits:
    """``make_splits`` on the comparisons from ``load_comparisons``."""
    cfg = cfg or load_config()
    return make_splits(load_comparisons(lang=cfg.lang, columns=COMPARISON_COLS), cfg)


def eligibility_table(annotators: pd.DataFrame) -> pd.DataFrame:
    """Annotators per country and group: all of them, and how many are eligible (dev and test)."""
    t = annotators.pivot_table(
        index="country", columns="group", values="eligible", aggfunc=["size", "sum"], observed=False
    ).fillna(0)
    t.columns = [f"{g} {'users' if a == 'size' else 'eligible'}" for a, g in t.columns]
    t = t[["train users", "dev users", "dev eligible", "test users", "test eligible"]].astype(int)
    t.loc["total"] = t.sum()
    return t


def main() -> None:
    """``uv run show-splits``: print the split's sizes and the eligibility table."""
    cfg = load_config()
    ann, comps = load_splits(cfg)
    print(
        f"Split of {cfg.lang} annotators, seed {cfg.seed}, eligible = pool and test >= {cfg.min_per_side}\n"
    )
    print(eligibility_table(ann).to_string())
    print()
    print(
        comps.groupby(["group", "role"], observed=True, dropna=False).size().rename("comparisons").to_string()
    )


if __name__ == "__main__":
    main()
