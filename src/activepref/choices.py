"""The recorded choices of one split group, with the embeddings of their candidates.

    train = load_choices("train")                      # fits the shared model
    users = held_out_users("dev")                      # eligible dev users, pool and test sides
    data = [u.project(model.A) for u in users]         # UserData for run_experiment

This module joins three sources on ``comparison_id``: the split (``activepref.splits``), the choices
(``activepref.data``) and the embeddings and token counts (``activepref.embeddings``). The embeddings are
e5's by default; ``encoder="qwen"`` or ``"lora"`` takes the Qwen hidden states of ``activepref.lora``
instead (the token counts stay e5's). It does not depend on the language: the split's IDs say which comparisons to load. The split only keeps
comparisons with four candidates, so every embedding here is finite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from activepref.data import load_comparisons
from activepref.embeddings import load_embeddings, load_token_counts
from activepref.experiment import UserData
from activepref.selection import QuestionSet
from activepref.splits import GROUPS, ROLES, Splits, load_splits


@dataclass(frozen=True)
class Choices:
    """``n`` comparisons: who answered, what they chose, and the candidates' embeddings and lengths.

    ``n_tokens`` is the length of each response in e5 tokens, untruncated (the candidate's token
    count minus its prompt's).
    """

    comparison_id: np.ndarray  # (n,)
    annotator_id: np.ndarray  # (n,)
    chosen: np.ndarray  # (n,) index of the chosen candidate
    E: np.ndarray  # (n, C, d) float32
    n_tokens: np.ndarray  # (n, C)

    def __len__(self) -> int:
        return len(self.comparison_id)

    def subset(self, rows: np.ndarray | slice) -> Choices:
        return Choices(*(getattr(self, f)[rows] for f in self.__dataclass_fields__))

    def users(self) -> tuple[np.ndarray, np.ndarray]:
        """The distinct annotators (sorted) and, for each comparison, the index of its annotator."""
        return np.unique(self.annotator_id, return_inverse=True)


def _embeddings(ids: pd.Index, encoder: str) -> np.ndarray:
    if encoder == "e5":
        return load_embeddings(ids)
    from activepref.lora import load_encoder_embeddings

    return load_encoder_embeddings(ids, encoder)


def _attach(comps: pd.DataFrame, encoder: str = "e5") -> Choices:
    """Choices, lengths and embeddings for the rows of a ``Splits.comparisons`` frame, in its order."""
    ids = pd.Index(comps["comparison_id"])
    chosen = load_comparisons(columns=["comparison_id", "chosen"]).set_index("comparison_id")["chosen"]
    chosen = chosen.reindex(ids)
    if chosen.isna().any():
        raise ValueError("Some comparisons of the split are missing from load_comparisons().")
    E = _embeddings(ids, encoder)
    tokens = load_token_counts()
    tokens = tokens[tokens["comparison_id"].isin(ids)]
    n_tokens = np.full(E.shape[:2], np.nan)
    n_tokens[ids.get_indexer(tokens["comparison_id"]), tokens["cand"]] = (
        tokens["n_tokens"] - tokens["n_prompt_tokens"]
    )
    bad = ~(n_tokens > 0).all(axis=1)  # also catches NaN: a candidate missing from the token counts
    if bad.any():
        raise ValueError(f"Missing or non-positive token counts for {ids[bad][:5].tolist()} ...")
    return Choices(
        comparison_id=ids.to_numpy(),
        annotator_id=comps["annotator_id"].to_numpy(),
        chosen=chosen.to_numpy(dtype=np.intp),
        E=E,
        n_tokens=n_tokens,
    )


def load_choices(
    group: str, role: str | None = None, splits: Splits | None = None, encoder: str = "e5"
) -> Choices:
    """Every comparison of ``group`` (``train``, ``dev`` or ``test``), or only its ``role`` side."""
    if group not in GROUPS or (role is not None and role not in ROLES):
        raise ValueError(f"Unknown group {group!r} or role {role!r}.")
    comps = (splits or load_splits()).comparisons
    keep = comps["group"] == group
    if role is not None:
        keep &= comps["role"] == role
    return _attach(comps[keep], encoder)


@dataclass(frozen=True)
class HeldOutUser:
    """A dev or test user: the pool their questions are drawn from and their test comparisons."""

    user_id: str
    pool: Choices
    test: Choices

    def project(self, A: np.ndarray, b: np.ndarray | None = None) -> UserData:
        """The user in the format of ``activepref.experiment``, with features ``Z = E A^T`` and the
        shared model's slot intercepts ``b`` (C,) as logit offsets (none if omitted)."""

        def questions(c: Choices) -> QuestionSet:
            return QuestionSet.from_embeddings(c.comparison_id, c.E, A, b=b)

        return UserData(
            self.user_id, questions(self.pool), self.pool.chosen, questions(self.test), self.test.chosen
        )


def held_out_users(
    group: str, *, min_per_side: int | None = None, splits: Splits | None = None, encoder: str = "e5"
) -> list[HeldOutUser]:
    """The users of ``group`` (``dev`` or ``test``), sorted by ID.

    By default only eligible users (see ``activepref.splits``); with ``min_per_side``, every user
    with at least that many comparisons in their pool and in their test set.
    """
    if group not in ("dev", "test"):
        raise ValueError(f"Only dev and test users have a pool and a test set, not {group!r}.")
    splits = splits or load_splits()
    ann = splits.annotators[splits.annotators["group"] == group]
    if min_per_side is None:
        keep = ann["eligible"]
    else:
        keep = (ann["n_pool"] >= min_per_side) & (ann["n_test"] >= min_per_side)
    ids = set(ann.loc[keep, "annotator_id"])
    comps = splits.comparisons
    comps = comps[(comps["group"] == group) & comps["annotator_id"].isin(ids)]
    # Sorted so that each user's pool, then test set, are contiguous: subsets are views, not copies.
    comps = comps.sort_values(["annotator_id", "role", "comparison_id"], ignore_index=True)
    choices = _attach(comps, encoder)
    n_pool = (comps["role"] == "pool").groupby(comps["annotator_id"], sort=True).sum()
    users, start = [], 0
    for user_id, size in comps.groupby("annotator_id", sort=True).size().items():
        mid, end = start + n_pool[user_id], start + size
        users.append(HeldOutUser(user_id, choices.subset(slice(start, mid)), choices.subset(slice(mid, end))))
        start = end
    return users
