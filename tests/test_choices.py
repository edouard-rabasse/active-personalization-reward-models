"""Joining splits, choices and embeddings, with fake data loaders (no download needed)."""

import zlib

import numpy as np
import pandas as pd
import pytest

from activepref import choices as M
from activepref import splits as S

D = 8


def _embedding(comparison_id: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(comparison_id.encode()))
    return rng.standard_normal((4, D)).astype(np.float32)


@pytest.fixture(scope="module")
def data():
    """60 users with 2 to 30 conversations of 1 to 3 turns; chosen and lengths derived from the ID.

    A few French rows check that nothing depends on the language.
    """
    rng = np.random.default_rng(0)
    rows = []
    for a in range(60):
        for c in range(rng.integers(2, 30)):
            for t in range(1, rng.integers(1, 4) + 1):
                cid = f"{a}x{c}-{t}"
                rows.append(
                    {
                        "comparison_id": cid,
                        "conversation_id": f"{a}x{c}",
                        "annotator_id": f"u{a:02d}",
                        "lang": "fr" if a % 13 == 0 else "en",
                        "country": "india",
                        "n_responses": 4,
                        "chosen": zlib.crc32(cid.encode()) % 4,
                    }
                )
    return pd.DataFrame(rows).sample(frac=1, random_state=0)  # row order must not matter


@pytest.fixture(scope="module")
def splits(data):
    return S.make_splits(data, S.SplitConfig(seed=3, min_per_side=10))


def _lengths(comparison_id: str) -> np.ndarray:
    return np.arange(4) * 10 + len(comparison_id)


@pytest.fixture(autouse=True)
def fake_loaders(data, monkeypatch):
    def load_comparisons(lang=None, columns=None):
        assert lang is None  # the IDs select the rows, whatever their language
        return data[columns]

    tokens = pd.DataFrame(
        [(cid, j, 100 + n, 100) for cid in data["comparison_id"] for j, n in enumerate(_lengths(cid))],
        columns=["comparison_id", "cand", "n_tokens", "n_prompt_tokens"],
    ).sample(frac=1, random_state=1)
    monkeypatch.setattr(M, "load_comparisons", load_comparisons)
    monkeypatch.setattr(M, "load_token_counts", lambda: tokens)
    monkeypatch.setattr(M, "load_embeddings", lambda ids: np.stack([_embedding(i) for i in ids]))


def _check_aligned(c: M.Choices, data: pd.DataFrame) -> None:
    truth = data.set_index("comparison_id").loc[c.comparison_id]
    np.testing.assert_array_equal(c.chosen, truth["chosen"])
    np.testing.assert_array_equal(c.annotator_id, truth["annotator_id"])
    np.testing.assert_array_equal(c.n_tokens, np.stack([_lengths(i) for i in c.comparison_id]))
    np.testing.assert_array_equal(c.E, np.stack([_embedding(i) for i in c.comparison_id]))


def test_load_choices_keeps_one_group(data, splits):
    train = M.load_choices("train", splits=splits)
    expected = splits.comparisons.loc[splits.comparisons["group"] == "train", "comparison_id"]
    assert sorted(train.comparison_id) == sorted(expected)
    _check_aligned(train, data)
    pool = M.load_choices("dev", "pool", splits=splits)
    roles = splits.comparisons.set_index("comparison_id").loc[pool.comparison_id]
    assert (roles["group"] == "dev").all() and (roles["role"] == "pool").all()


def test_users_index(splits):
    train = M.load_choices("train", splits=splits)
    ids, index = train.users()
    np.testing.assert_array_equal(ids[index], train.annotator_id)
    assert list(ids) == sorted(set(train.annotator_id))


def test_held_out_users_are_eligible_and_split_by_role(data, splits):
    users = M.held_out_users("test", splits=splits)
    ann = splits.annotators.set_index("annotator_id")
    assert [u.user_id for u in users] == sorted(ann.index[(ann["group"] == "test") & ann["eligible"]])
    role = splits.comparisons.set_index("comparison_id")["role"]
    for u in users:
        assert (role.loc[u.pool.comparison_id] == "pool").all()
        assert (role.loc[u.test.comparison_id] == "test").all()
        assert len(u.pool) == ann.loc[u.user_id, "n_pool"] and len(u.test) == ann.loc[u.user_id, "n_test"]
        assert set(u.pool.annotator_id) == set(u.test.annotator_id) == {u.user_id}
        _check_aligned(u.pool, data)
        _check_aligned(u.test, data)


def test_min_per_side_overrides_eligibility(splits):
    ann = splits.annotators
    everyone = M.held_out_users("dev", min_per_side=1, splits=splits)
    expected = ann[(ann["group"] == "dev") & (ann["n_pool"] >= 1) & (ann["n_test"] >= 1)]
    assert len(everyone) == len(expected) > len(M.held_out_users("dev", splits=splits))


@pytest.mark.parametrize("group", ["train", "tset"])
def test_only_dev_and_test_users_have_a_pool(splits, group):
    with pytest.raises(ValueError):
        M.held_out_users(group, splits=splits)


def test_other_language_split(data):
    fr = S.make_splits(data, S.SplitConfig(seed=3, lang="fr", train=0.5, dev=0.0, test=0.5, min_per_side=1))
    train = M.load_choices("train", splits=fr)
    assert len(train) > 0 and set(data.set_index("comparison_id").loc[train.comparison_id, "lang"]) == {"fr"}
    _check_aligned(train, data)


def test_user_subsets_are_views(splits):
    user = M.held_out_users("test", splits=splits)[0]
    assert user.pool.E.base is not None and user.test.E.base is not None


def test_project_gives_experiment_users(splits):
    user = M.held_out_users("dev", splits=splits)[0]
    A = np.random.default_rng(0).standard_normal((3, D))
    data = user.project(A)
    np.testing.assert_allclose(data.pool.Z, user.pool.E.astype(np.float64) @ A.T, rtol=1e-6)
    np.testing.assert_array_equal(data.test.ids, user.test.comparison_id)
    np.testing.assert_array_equal(data.pool_chosen, user.pool.chosen)


def test_missing_token_counts_are_refused(splits, monkeypatch):
    tokens = M.load_token_counts()
    monkeypatch.setattr(M, "load_token_counts", lambda: tokens.iloc[1:])
    with pytest.raises(ValueError, match="token counts"):
        M.load_choices("train", splits=splits)
