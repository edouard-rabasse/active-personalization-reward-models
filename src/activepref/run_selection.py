"""Run the selection experiment on the dev or test users and write its tables and figure.

    uv run run-selection --group dev

For the clean pool answers and for each level of label noise (R1), every strategy is replayed on
every eligible user of the group. Two kinds of output:

- ``results/selection/<group>/``, tracked by git, holds aggregates only:
    - ``curves.csv``: mean accuracy and log-likelihood per strategy after each ``k``;
    - ``tests.csv``: H1 and H1b per metric and noise level, Holm-adjusted within each metric;
    - ``descriptive.csv``: other contrasts, with unadjusted p-values (not confirmatory);
    - ``agreement.csv``: how often mutual information asks the same question as D-optimal, per ``k``;
    - ``summary.json``: the reference points (no adaptation, oracle);
    - ``curves.png`` / ``curves.pdf``: the curves on clean answers.
- ``data/selection/<group>/``, not tracked, holds the per-user tables, which contain annotator IDs.

Use ``--group dev`` while developing. The test users are meant to be run once.

``--variant slots`` runs the same experiment with the shared model that has slot intercepts
(``results/shared_model_slots/``), a second analysis added after the plan. Its outputs go to
``results/selection_slots/<group>/`` and ``data/selection_slots/<group>/``, so the pre-specified
results in ``results/selection/`` are never overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from activepref.choices import held_out_users
from activepref.data import data_dir
from activepref.experiment import run_experiment, selector_agreement
from activepref.shared_model import VARIANTS, load_shared_model
from activepref.splits import LANGS, load_splits
from activepref.stats import compare, mean_curves, user_auc

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("accuracy", "log_lik")
NOISE_LEVELS = (0.0, 0.1, 0.2)  # share of pool answers flipped; 0 is the main analysis, the rest is R1
# Contrasts outside the confirmatory family, reported without adjustment.
DESCRIPTIVE_CONTRASTS = [
    ("MI vs D-optimal", "mutual_information", "d_optimal"),
    ("MI vs random", "mutual_information", "random"),
    ("Uncertainty vs random", "uncertainty", "random"),
    ("Disagreement vs random", "disagreement", "random"),
]
# Strategy -> (label, color, marker). Colors are a colorblind-checked categorical palette; the markers
# and the table in curves.csv carry the identity for readers who cannot rely on color.
STYLE = {
    "random": ("Random", "#2a78d6", "o"),
    "uncertainty": ("Uncertainty", "#eb6834", "s"),
    "d_optimal": ("D-optimal", "#1baf7a", "D"),
    "mutual_information": ("Mutual information", "#eda100", "^"),
    "disagreement": ("Disagreement (fixed)", "#e87ba4", "v"),
}


def analyze(results: pd.DataFrame, label_noise: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mean curves (long format), the H1 / H1b tests and the descriptive contrasts of one run."""
    curves, tests, extra = [], [], []
    for metric in METRICS:
        auc = user_auc(results, metric)
        curve = mean_curves(results, metric).stack().rename("value").reset_index()
        curves.append(curve.assign(metric=metric, label_noise=label_noise))
        tests.append(compare(auc).assign(metric=metric, label_noise=label_noise))
        described = compare(auc, DESCRIPTIVE_CONTRASTS).drop(columns=["p_holm", "reject"])
        extra.append(
            described.rename(columns={"hypothesis": "contrast"}).assign(
                metric=metric, label_noise=label_noise
            )
        )
    first = ["label_noise", "metric"]

    def ordered(parts: list[pd.DataFrame]) -> pd.DataFrame:
        table = pd.concat(parts, ignore_index=True)
        return table[[*first, *[c for c in table.columns if c not in first]]]

    return ordered(curves)[[*first, "strategy", "k", "value"]], ordered(tests), ordered(extra)


def plot_curves(
    curves: pd.DataFrame, reference: dict[str, float], n_users: int, group: str, out: Path, note: str = ""
) -> None:
    """Accuracy and log-likelihood against the number of questions, on clean answers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    panels = [
        ("accuracy", "Top-1 accuracy on held-out comparisons", "no_adaptation", "oracle"),
        ("log_lik", "Log-likelihood per held-out comparison", "no_adaptation_log_lik", "oracle_log_lik"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="white")
    clean = curves[curves["label_noise"] == 0]
    for ax, (metric, title, start, oracle) in zip(axes, panels, strict=True):
        data = clean[clean["metric"] == metric]
        for name, (label, color, marker) in STYLE.items():
            line = data[data["strategy"] == name].sort_values("k")
            ax.plot(line["k"], line["value"], color=color, marker=marker, lw=2, ms=5, label=label)
        for key, text, va in ((oracle, "Oracle (whole pool)", "bottom"), (start, "No adaptation", "top")):
            ax.axhline(reference[key], color=muted, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.annotate(
                text, (0.99, reference[key]), xycoords=("axes fraction", "data"), xytext=(0, 3 if va == "bottom" else -3),
                textcoords="offset points", ha="right", va=va, fontsize=8.5, color=muted,
            )  # fmt: skip
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("Questions asked (k)", color=muted)
        ax.set_xticks(range(0, int(data["k"].max()) + 1, 2))
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.margins(y=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9.5, labelcolor=ink)
    fig.suptitle(
        f"{group.capitalize()} users (n = {n_users}), clean answers{note}",
        x=0.01,
        ha="left",
        fontsize=10,
        color=muted,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    for suffix in (".png", ".pdf"):
        fig.savefig(out.with_suffix(suffix), dpi=200)
    plt.close(fig)


def output_name(variant: str, lang: str = "en") -> str:
    """The results folder of a variant: ``selection`` for the model of the plan, under ``<lang>/``
    for languages other than English."""
    name = "selection" if variant == "base" else f"selection_{variant}"
    return name if lang == "en" else f"{lang}/{name}"


def run(group: str, seed: int = 0, variant: str = "base", lang: str = "en") -> dict[str, pd.DataFrame | dict]:
    """Replay every strategy on the eligible users of ``group`` in ``lang`` and write the outputs."""
    model = load_shared_model(variant=variant, lang=lang)
    prior = model.prior()
    users = [u.project(model.A, model.b) for u in held_out_users(group, splits=load_splits(lang=lang))]
    private = data_dir() / output_name(variant, lang) / group
    private.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[pd.DataFrame]] = {"curves": [], "tests": [], "descriptive": []}
    summary = {"group": group, "n_users": len(users), "K": model.K, "seed": seed}
    if lang != "en":
        summary = {"lang": lang, **summary}
    for noise in NOISE_LEVELS:
        results, per_user = run_experiment(users, prior, model.W, label_noise=noise, seed=seed)
        tag = f"noise{round(100 * noise):02d}"
        results.to_parquet(private / f"results_{tag}.parquet", index=False)
        per_user.to_parquet(private / f"users_{tag}.parquet", index=False)
        for key, table in zip(parts, analyze(results, noise), strict=True):
            parts[key].append(table)
        summary[tag] = per_user.drop(columns=["user_id", "n_pool", "n_test"]).mean().round(6).to_dict()
    per_step = selector_agreement(users, prior, seed=seed)
    per_step.to_parquet(private / "agreement.parquet", index=False)
    agreement = per_step.groupby("k").agg(
        same_question=("same_question", "mean"), rank_corr=("rank_corr", "mean"), n_users=("user_id", "size")
    )
    tables = {key: pd.concat(value, ignore_index=True) for key, value in parts.items()}
    tables["agreement"] = agreement.reset_index()
    if variant != "base":
        summary = {"variant": variant, **summary}
    out = ROOT / "results" / output_name(variant, lang) / group
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    note = "" if model.b is None else ", shared model with slot intercepts"
    note += "" if lang == "en" else f", {lang}"
    plot_curves(tables["curves"], summary["noise00"], len(users), group, out / "curves", note)
    return {**tables, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the selection experiment (H1, H1b, R1).")
    parser.add_argument("--group", choices=["dev", "test"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--variant", choices=list(VARIANTS), default="base", help="slots: the second analysis"
    )
    parser.add_argument("--lang", choices=LANGS, default="en", help="language of the split (R2)")
    args = parser.parse_args()
    out = run(args.group, args.seed, args.variant, args.lang)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(out["summary"], indent=2))
    curves = out["curves"]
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
        "p_value",
        "p_holm",
        "reject",
    ]
    print(out["tests"][cols].round(4).to_string(index=False))
    extra = out["descriptive"]
    cols = ["metric", "contrast", "mean_diff", "ci_low", "ci_high", "p_value"]
    print(extra.loc[extra["label_noise"] == 0, cols].round(4).to_string(index=False))
    print(out["agreement"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
