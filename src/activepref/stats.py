"""Pre-specified analysis of the replay results (H1, H1b).

    auc = user_auc(results)            # one row per user, one column per strategy
    table = compare(auc)               # H1 and H1b, Holm-adjusted
    curves = mean_curves(results)      # mean accuracy per strategy after k questions

Accuracy is the primary metric. ``metric="log_lik"`` gives the same analysis on the test
log-likelihood, a secondary metric added after the dev run and before the test run (a deviation
from the plan): H1 and H1b are then adjusted together within that metric.

Each user counts once: the five seeds of the random strategy are averaged within the user before
anything is compared across users.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# The confirmatory family: (name, strategy, reference). Tested together, Holm-adjusted.
PRIMARY_CONTRASTS = [
    ("H1", "d_optimal", "random"),
    ("H1b", "d_optimal", "disagreement"),
]


def user_auc(results: pd.DataFrame, metric: str = "accuracy") -> pd.DataFrame:
    """Each user's mean test ``metric`` over ``k = 1..k_max``, per strategy.

    ``k = 0`` is left out: no question has been asked, so it is the same number for every strategy.
    """
    asked = results[results["k"] >= 1]
    per_run = asked.groupby(["user_id", "strategy", "seed"])[metric].mean()
    return per_run.groupby(["user_id", "strategy"]).mean().unstack("strategy")


def mean_curves(results: pd.DataFrame, metric: str = "accuracy") -> pd.DataFrame:
    """Mean ``metric`` across users after each ``k``: one row per ``k``, one column per strategy."""
    per_user = results.groupby(["user_id", "strategy", "k"])[metric].mean()
    return per_user.groupby(["strategy", "k"]).mean().unstack("strategy")


def paired_test(a: np.ndarray, b: np.ndarray, *, n_boot: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test of ``a`` against ``b``, one value per user.

    Also returns the mean difference ``a - b`` with a 95% percentile bootstrap interval, resampling
    users. Users with a zero difference are dropped by the test, as is standard.
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    p_value = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        "n_users": len(diff),
        "mean_diff": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": p_value,
    }


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values: reject where the adjusted value is below alpha."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    scaled = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def compare(
    auc: pd.DataFrame,
    contrasts: list[tuple[str, str, str]] = PRIMARY_CONTRASTS,
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Test each contrast on per-user AUC and adjust the p-values across the family with Holm."""
    rows = []
    for name, strategy, reference in contrasts:
        stats = paired_test(auc[strategy], auc[reference], n_boot=n_boot, seed=seed)
        rows.append(
            {
                "hypothesis": name,
                "strategy": strategy,
                "reference": reference,
                "mean_strategy": float(auc[strategy].mean()),
                "mean_reference": float(auc[reference].mean()),
                **stats,
            }
        )
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p_value"].to_numpy())
    table["reject"] = table["p_holm"] < alpha
    return table
