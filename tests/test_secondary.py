"""S1 table on hand-made results (no data, no fit)."""

import numpy as np
import pandas as pd
import pytest

from activepref.choices import Choices, HeldOutUser
from activepref.factor_model import LinearFit
from activepref.secondary import KS, s1_table, score_global

USERS = [f"u{i}" for i in range(30)]


def _results(gain_per_question: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every user starts at the global model's level; D-optimal gains ``gain_per_question`` per question,
    random gains nothing. Random has two seeds whose average is the stated value."""
    rng = np.random.default_rng(0)
    base = pd.Series(rng.uniform(0.3, 0.5, len(USERS)), index=USERS)
    rows = []
    for u in USERS:
        for k in range(11):
            rows.append((u, "d_optimal", 0, k, base[u] + gain_per_question * k, -1.3 + gain_per_question * k))
            for seed, wobble in ((0, 0.01), (1, -0.01)):
                rows.append((u, "random", seed, k, base[u] + wobble, -1.3 + wobble))
    results = pd.DataFrame(rows, columns=["user_id", "strategy", "seed", "k", "accuracy", "log_lik"])
    per_user = pd.DataFrame(
        {
            "user_id": USERS[::-1],  # another order than the global scores: rows must be matched by ID
            "no_adaptation": base[USERS[::-1]].to_numpy(),
            "oracle": base[USERS[::-1]].to_numpy() + 0.2,
            "no_adaptation_log_lik": -1.3,
            "oracle_log_lik": -1.1,
        }
    )
    noise = rng.normal(0, 0.002, len(USERS))
    global_scores = pd.DataFrame(
        {"user_id": USERS, "global_accuracy": base.to_numpy() + noise, "global_log_lik": -1.3 + noise}
    )
    return results, per_user, global_scores


def test_s1_table_compares_each_k_with_the_global_model():
    table = s1_table(*_results(0.01), n_boot=300).set_index(["metric", "model", "k"])
    for metric in ("accuracy", "log_lik"):
        for k in KS:
            row = table.loc[(metric, "d_optimal", k)]
            assert row["mean_diff"] == pytest.approx(0.01 * k, abs=2e-3)
            assert row["p_holm"] >= row["p_value"] and row["p_holm"] < 0.01
            flat = table.loc[(metric, "random", k)]  # the two seeds average out: no gain over global
            assert abs(flat["mean_diff"]) < 2e-3 and flat["p_value"] > 0.05
        assert abs(table.loc[(metric, "no adaptation", 0), "mean_diff"]) < 2e-3
        assert table.loc[(metric, "oracle (whole pool)", "all"), "mean_diff"] == pytest.approx(0.2, abs=2e-3)
    # Only D-optimal on accuracy is confirmatory, and only those rows carry a Holm adjustment family.
    confirmatory = table[table["confirmatory"]]
    assert len(confirmatory) == len(KS)
    assert set(confirmatory.index.get_level_values("model")) == {"d_optimal"}
    assert np.isnan(table.loc[("accuracy", "no adaptation", 0), "p_holm"])


def test_score_global_uses_the_test_side_for_scores_and_the_pool_for_atypicality():
    rng = np.random.default_rng(1)
    theta = rng.standard_normal(6)

    def side(n: int, right: float) -> Choices:
        E = rng.standard_normal((n, 4, 6)).astype(np.float32)
        best = (E @ theta).argmax(axis=1)
        wrong = (best + 1) % 4
        chosen = np.where(np.arange(n) < right * n, best, wrong)  # the model is right on that share
        ids = np.array([f"c{i}" for i in range(n)])
        return Choices(ids, np.full(n, "u"), chosen, E, np.ones((n, 4)))

    user = HeldOutUser("u", pool=side(20, 0.25), test=side(40, 0.75))
    scores = score_global(LinearFit(theta, np.zeros(4), None), [user])
    assert scores["global_accuracy"][0] == pytest.approx(0.75)
    assert scores["atypicality"][0] == pytest.approx(0.75)  # wrong on 75% of the pool
    assert scores["global_log_lik"][0] < 0
