"""S1 and S2: personalized against global, and which users gain most.

S1: does a personalized model beat a single global model after k questions?

    uv run secondary --group dev

The global model is one weight vector over the raw embeddings, fitted on the train users and
ignoring who is answering (``fit_linear``). Its penalty is the one with the best dev log-likelihood,
as in ``results/shared_model/selection.csv``. It is compared, on each held-out user's test
comparisons, with the personalized model after ``k = 3, 5, 10`` questions (Section 3.6 of the plan).

The confirmatory S1 contrasts use D-optimal questions, on top-1 accuracy, Holm-adjusted across the
three values of ``k``. The same contrasts are reported for the log-likelihood and for the other
strategies, and for the two reference points that need no selection: no adaptation (``k = 0``) and
the oracle (the user's whole pool).

S2: are the gains largest for atypical users? Each user's gain over the global model, measured
on their test comparisons, is regressed on their atypicality (the global model's error rate on their
*pool*, which shares no comparison with the test set) and their country. Within one language the
language term of the plan is constant and drops out. The gain is that of D-optimal after ten
questions, and of the whole pool as a second outcome; standard errors are heteroskedasticity-robust
(HC3) and the intervals are bootstrapped over users.

Outputs: ``results/secondary/<group>/s1.csv``, ``s2.csv`` and ``secondary.json`` (aggregates only).
The per-user table goes to ``data/secondary/<group>/``.
"""

from __future__ import annotations

import argparse
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from activepref.choices import HeldOutUser, held_out_users, load_choices
from activepref.data import data_dir
from activepref.experiment import run_experiment
from activepref.factor_model import LinearFit, fit_linear
from activepref.shared_model import (
    VARIANTS,
    encoder_kwargs,
    load_config,
    load_shared_model,
    score_linear,
    summarize,
    variant_suffix,
)
from activepref.splits import load_splits
from activepref.stats import holm, paired_test

ROOT = Path(__file__).resolve().parents[2]
KS = (3, 5, 10)  # pre-specified
PRIMARY = ("d_optimal", "accuracy")


def fit_global(variant: str = "base", log=print) -> tuple[LinearFit, float]:
    """The global model and its penalty, chosen on the dev users among ``global_lam``."""
    cfg = load_config(VARIANTS[variant][0])
    splits = load_splits()
    train = load_choices("train", splits=splits, **encoder_kwargs(cfg))
    dev = held_out_users("dev", min_per_side=cfg.dev_min_per_side, splits=splits, **encoder_kwargs(cfg))
    best = None
    for lam in cfg.global_lam:
        fit = fit_linear(
            train.E,
            train.chosen,
            lam,
            max_iter=cfg.max_iter,
            tol=cfg.tol_shared,
            slot_intercepts=cfg.slot_intercepts,
        )
        stats = summarize(score_linear(fit, lambda c: c.E, dev))
        log(f"global lam={lam:<5g} dev ll {stats['ll_k0']:.5f} acc {stats['acc_k0']:.4f}")
        if fit.info.converged and (best is None or stats["ll_k0"] > best[0]):  # ties keep the smaller lam
            best = (stats["ll_k0"], fit, lam)
    if best is None:
        raise RuntimeError("No global model converged.")
    return best[1], best[2]


def score_global(fit: LinearFit, users: list[HeldOutUser]) -> pd.DataFrame:
    """Per user: the global model's test accuracy and log-likelihood, and the user's atypicality
    (its error rate on the user's pool, which shares no comparison with the test set)."""
    test = score_linear(fit, lambda c: c.E, users)
    flipped = [HeldOutUser(u.user_id, u.test, u.pool) for u in users]  # score the pool side
    pool = score_linear(fit, lambda c: c.E, flipped)
    return pd.DataFrame(
        {
            "user_id": [u.user_id for u in users],
            "global_accuracy": test["acc_k0"].to_numpy(),
            "global_log_lik": test["ll_k0"].to_numpy(),
            "atypicality": 1 - pool["acc_k0"].to_numpy(),
        }
    )


def s1_table(
    results: pd.DataFrame, per_user: pd.DataFrame, global_scores: pd.DataFrame, n_boot: int = 10_000
) -> pd.DataFrame:
    """Personalized against global, per metric: each strategy at each ``k`` of ``KS``, plus the two
    reference points. ``p_holm`` adjusts the three ``k`` of one strategy and one metric together."""
    g = global_scores.set_index("user_id")
    per_user = per_user.set_index("user_id").loc[g.index]
    at_k = (
        results[results["k"].isin(KS)].groupby(["user_id", "strategy", "k"])[["accuracy", "log_lik"]].mean()
    )
    rows = []
    for metric in ("accuracy", "log_lik"):
        reference = g[f"global_{metric}"]

        def contrast(model: str, k, values: pd.Series, metric=metric, reference=reference) -> dict:
            test = paired_test(values.loc[reference.index], reference, n_boot=n_boot)
            means = {"mean_personalized": values.mean(), "mean_global": reference.mean()}
            return {"metric": metric, "model": model, "k": k, **means, **test}

        suffix = "" if metric == "accuracy" else "_log_lik"
        rows.append(contrast("no adaptation", 0, per_user[f"no_adaptation{suffix}"]))
        for strategy in sorted(results["strategy"].unique()):
            block = [
                contrast(strategy, k, at_k.loc[(slice(None), strategy, k), metric].droplevel([1, 2]))
                for k in KS
            ]
            for row, p in zip(block, holm([r["p_value"] for r in block]), strict=True):
                rows.append({**row, "p_holm": p})
        rows.append(contrast("oracle (whole pool)", "all", per_user[f"oracle{suffix}"]))
    table = pd.DataFrame(rows)
    table["confirmatory"] = (table["model"] == PRIMARY[0]) & (table["metric"] == PRIMARY[1])
    return table


def s2_frame(
    results: pd.DataFrame, per_user: pd.DataFrame, global_scores: pd.DataFrame, k: int = 10
) -> pd.DataFrame:
    """Per user: atypicality and the gains over the global model that S2 explains.

    ``gain_<metric>_d_optimal``: D-optimal after ``k`` questions minus the global model.
    ``gain_<metric>_pool``: the estimate from the user's whole pool minus the global model.
    """
    frame = global_scores.merge(per_user, on="user_id")
    d_opt = results[(results["strategy"] == "d_optimal") & (results["k"] == k)].set_index("user_id")
    for metric, suffix in (("accuracy", ""), ("log_lik", "_log_lik")):
        reference = frame[f"global_{metric}"].to_numpy()
        frame[f"gain_{metric}_d_optimal"] = d_opt.loc[frame["user_id"], metric].to_numpy() - reference
        frame[f"gain_{metric}_pool"] = frame[f"oracle{suffix}"].to_numpy() - reference
    return frame


def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares coefficients of ``y`` on the columns of ``X``, and their HC3 standard errors."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    leverage = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    scaled = (y - X @ beta) / (1 - leverage)
    cov = XtX_inv @ (X * scaled[:, None] ** 2).T @ X @ XtX_inv
    return beta, np.sqrt(np.diag(cov))


def s2_table(frame: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Regression of each gain on atypicality and country: one row per outcome and term.

    Atypicality is in units of 10 points of global error rate, so its coefficient reads as the
    change in gain for a user the global model gets wrong 10 points more often. Countries enter as
    indicators against the most frequent one; a country with fewer than five users is dropped.
    """
    counts = frame["country"].astype(str).value_counts()
    kept = counts[counts >= 5].index.tolist()
    frame = frame[frame["country"].astype(str).isin(kept)]
    columns = [np.ones(len(frame)), frame["atypicality"].to_numpy() * 10]
    terms = ["intercept", "atypicality (per 10 points)"]
    for country in kept[1:]:
        columns.append((frame["country"].astype(str) == country).to_numpy(dtype=float))
        terms.append(f"country: {country} (vs {kept[0]})")
    X = np.column_stack(columns)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(frame), size=(n_boot, len(frame)))
    rows = []
    for metric in ("accuracy", "log_lik"):
        for model in ("d_optimal", "pool"):
            y = frame[f"gain_{metric}_{model}"].to_numpy()
            beta, se = ols(y, X)
            boot = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in draws])
            low, high = np.percentile(boot, [2.5, 97.5], axis=0)
            for j, term in enumerate(terms):
                rows.append(
                    {
                        "metric": metric,
                        "gain_of": "D-optimal, k = 10" if model == "d_optimal" else "whole pool",
                        "term": term,
                        "coef": beta[j],
                        "se_hc3": se[j],
                        "ci_low": low[j],
                        "ci_high": high[j],
                        "p_value": erfc(abs(beta[j] / se[j]) / sqrt(2)),
                        "n_users": len(frame),
                    }
                )
    return pd.DataFrame(rows)


def tercile_means(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean gains in the least, middle and most atypical thirds of the users (descriptive)."""
    third = pd.qcut(frame["atypicality"], 3, labels=["least atypical", "middle", "most atypical"])
    gains = [c for c in frame.columns if c.startswith("gain_")]
    out = frame.groupby(third, observed=True)[["atypicality", "global_accuracy", *gains]].mean()
    out.insert(0, "n_users", frame.groupby(third, observed=True).size())
    return out.reset_index(names="third")


def run(group: str, variant: str = "base", seed: int = 0) -> dict:
    fit, lam = fit_global(variant)
    model = load_shared_model(variant=variant)
    users = held_out_users(group, **encoder_kwargs(variant))
    global_scores = score_global(fit, users)
    projected = [u.project(model.A, model.b) for u in users]
    results, per_user = run_experiment(projected, model.prior(), model.W, seed=seed)
    table = s1_table(results, per_user, global_scores)
    annotators = load_splits().annotators.rename(columns={"annotator_id": "user_id"})
    frame = s2_frame(results, per_user, global_scores).merge(annotators[["user_id", "country"]], on="user_id")
    s2, thirds = s2_table(frame, seed=seed), tercile_means(frame)
    name = ("secondary" if variant == "base" else f"secondary_{variant}") + variant_suffix(variant)
    out, private = ROOT / "results" / name / group, data_dir() / name / group
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(private / "users.parquet", index=False)
    table.to_csv(out / "s1.csv", index=False, float_format="%.6g")
    s2.to_csv(out / "s2.csv", index=False, float_format="%.6g")
    thirds.to_csv(out / "s2_thirds.csv", index=False, float_format="%.6g")
    summary = {
        "group": group,
        "n_users": len(users),
        "global_lam": lam,
        "global_accuracy": round(float(global_scores["global_accuracy"].mean()), 6),
        "global_log_lik": round(float(global_scores["global_log_lik"].mean()), 6),
        "mean_atypicality": round(float(global_scores["atypicality"].mean()), 6),
    }
    summary["atypicality_sd"] = round(float(frame["atypicality"].std()), 6)
    summary["spearman_atypicality_gain"] = {
        c: round(float(frame["atypicality"].corr(frame[c], method="spearman")), 4)
        for c in frame.columns
        if c.startswith("gain_")
    }
    (out / "secondary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {"s1": table, "s2": s2, "thirds": thirds, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="S1 and S2: personalized against global; who gains most.")
    parser.add_argument("--group", choices=["dev", "test"], required=True)
    parser.add_argument("--variant", choices=list(VARIANTS), default="base")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = run(args.group, args.variant, args.seed)
    table, summary = out["s1"], out["summary"]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    print(json.dumps(summary, indent=2))
    cols = [
        "metric",
        "model",
        "k",
        "mean_personalized",
        "mean_global",
        "mean_diff",
        "ci_low",
        "ci_high",
        "p_value",
        "p_holm",
    ]
    shown = table[table["model"].isin(["no adaptation", "d_optimal", "random", "oracle (whole pool)"])]
    print(shown[cols].round(4).to_string(index=False))

    print("\nS2: gain over the global model ~ atypicality + country")
    print(out["s2"].round(4).to_string(index=False))
    print(out["thirds"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
