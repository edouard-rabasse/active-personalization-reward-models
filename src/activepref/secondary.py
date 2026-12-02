"""S1: does a personalized model beat a single global model after k questions?

    uv run secondary --group dev

The global model is one weight vector over the raw embeddings, fitted on the train users and
ignoring who is answering (``fit_linear``). Its penalty is the one with the best dev log-likelihood,
as in ``results/shared_model/selection.csv``. It is compared, on each held-out user's test
comparisons, with the personalized model after ``k = 3, 5, 10`` questions (Section 3.6 of the plan).

The confirmatory S1 contrasts use D-optimal questions, on top-1 accuracy, Holm-adjusted across the
three values of ``k``. The same contrasts are reported for the log-likelihood and for the other
strategies, and for the two reference points that need no selection: no adaptation (``k = 0``) and
the oracle (the user's whole pool).

Outputs: ``results/secondary/<group>/s1.csv`` and ``s1.json`` (aggregates only). The per-user table,
which also holds each user's atypicality for S2 (the global model's error rate on their *pool*),
goes to ``data/secondary/<group>/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def run(group: str, variant: str = "base", seed: int = 0) -> tuple[pd.DataFrame, dict]:
    fit, lam = fit_global(variant)
    model = load_shared_model(variant=variant)
    users = held_out_users(group, **encoder_kwargs(variant))
    global_scores = score_global(fit, users)
    projected = [u.project(model.A, model.b) for u in users]
    results, per_user = run_experiment(projected, model.prior(), model.W, seed=seed)
    table = s1_table(results, per_user, global_scores)
    name = ("secondary" if variant == "base" else f"secondary_{variant}") + variant_suffix(variant)
    out, private = ROOT / "results" / name / group, data_dir() / name / group
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    global_scores.merge(per_user, on="user_id").to_parquet(private / "users.parquet", index=False)
    table.to_csv(out / "s1.csv", index=False, float_format="%.6g")
    summary = {
        "group": group,
        "n_users": len(users),
        "global_lam": lam,
        "global_accuracy": round(float(global_scores["global_accuracy"].mean()), 6),
        "global_log_lik": round(float(global_scores["global_log_lik"].mean()), 6),
        "mean_atypicality": round(float(global_scores["atypicality"].mean()), 6),
    }
    (out / "s1.json").write_text(json.dumps(summary, indent=2) + "\n")
    return table, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="S1: personalized model against the global model.")
    parser.add_argument("--group", choices=["dev", "test"], required=True)
    parser.add_argument("--variant", choices=list(VARIANTS), default="base")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    table, summary = run(args.group, args.variant, args.seed)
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


if __name__ == "__main__":
    main()
