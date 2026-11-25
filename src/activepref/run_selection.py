"""Run the selection experiment on the dev or test users and write its tables.

    uv run run-selection --group dev

For the clean pool answers and for each level of label noise (R1), every strategy is replayed on
every eligible user of the group. Two kinds of output:

- ``results/selection/<group>/``, tracked by git, holds aggregates only: the mean curves per metric
  (``curves.csv``), the H1 / H1b tests per metric and noise level (``tests.csv``) and the reference
  points (``summary.json``).
- ``data/selection/<group>/``, not tracked, holds the per-user tables, which contain annotator IDs.

Use ``--group dev`` while developing. The test users are meant to be run once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from activepref.choices import held_out_users
from activepref.data import data_dir
from activepref.experiment import run_experiment
from activepref.shared_model import load_shared_model
from activepref.stats import compare, mean_curves, user_auc

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("accuracy", "log_lik")
NOISE_LEVELS = (0.0, 0.1, 0.2)  # share of pool answers flipped; 0 is the main analysis, the rest is R1


def analyze(results: pd.DataFrame, label_noise: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The mean curves (long format) and the H1 / H1b tests of one run, for both metrics."""
    curves, tests = [], []
    for metric in METRICS:
        curve = mean_curves(results, metric).stack().rename("value").reset_index()
        curves.append(curve.assign(metric=metric, label_noise=label_noise))
        tests.append(compare(user_auc(results, metric)).assign(metric=metric, label_noise=label_noise))
    first = ["label_noise", "metric"]
    curves, tests = pd.concat(curves, ignore_index=True), pd.concat(tests, ignore_index=True)
    return (
        curves[[*first, "strategy", "k", "value"]],
        tests[[*first, *[c for c in tests.columns if c not in first]]],
    )


def run(group: str, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Replay every strategy on the eligible users of ``group`` and write the outputs."""
    model = load_shared_model()
    users = [u.project(model.A) for u in held_out_users(group)]
    private = data_dir() / "selection" / group
    private.mkdir(parents=True, exist_ok=True)
    curves, tests, summary = [], [], {"group": group, "n_users": len(users), "K": model.K, "seed": seed}
    for noise in NOISE_LEVELS:
        results, per_user = run_experiment(users, model.prior(), model.W, label_noise=noise, seed=seed)
        tag = f"noise{round(100 * noise):02d}"
        results.to_parquet(private / f"results_{tag}.parquet", index=False)
        per_user.to_parquet(private / f"users_{tag}.parquet", index=False)
        c, t = analyze(results, noise)
        curves.append(c)
        tests.append(t)
        summary[tag] = per_user.drop(columns=["user_id", "n_pool", "n_test"]).mean().round(6).to_dict()
    curves, tests = pd.concat(curves, ignore_index=True), pd.concat(tests, ignore_index=True)
    out = ROOT / "results" / "selection" / group
    out.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out / "curves.csv", index=False, float_format="%.6g")
    tests.to_csv(out / "tests.csv", index=False, float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return curves, tests, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the selection experiment (H1, H1b, R1).")
    parser.add_argument("--group", choices=["dev", "test"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    curves, tests, summary = run(args.group, args.seed)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(summary, indent=2))
    final = curves[(curves["label_noise"] == 0) & curves["k"].isin([0, 5, 10])]
    print(final.pivot_table(index=["metric", "k"], columns="strategy", values="value").round(4))
    cols = [
        "label_noise",
        "metric",
        "hypothesis",
        "n_users",
        "mean_diff",
        "ci_low",
        "ci_high",
        "p_holm",
        "reject",
    ]
    print(tests[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
