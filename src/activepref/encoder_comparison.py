"""e5 against Qwen features (frozen and LoRA) for the selection experiment, side by side.

    uv run compare-encoders --group dev

Reads the aggregates that ``run-selection`` wrote for each variant (``results/selection*/<group>/``)
and writes ``results/encoders/<group>/comparison.csv``: per variant, on clean answers,
the reference points (no adaptation, oracle, their gap), the AUC of each strategy (the mean of its
curve over k = 0..10, which is the mean of the per-user AUCs) and the H1 / H1b tests. Variants that
have not been run on the group are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from activepref import lora
from activepref.run_selection import METRICS, STYLE, output_name
from activepref.splits import lang_suffix

ROOT = Path(__file__).resolve().parents[2]
# (variant, encoder, slot intercepts), in the order of the table.
ROWS = [
    ("base", "e5", False),
    ("qwen", "qwen", False),
    ("lora", "lora", False),
    ("slots", "e5", True),
    ("qwen_slots", "qwen", True),
    ("lora_slots", "lora", True),
]
REFERENCE = {"accuracy": ("no_adaptation", "oracle"), "log_lik": ("no_adaptation_log_lik", "oracle_log_lik")}


def variant_rows(variant: str, encoder: str, slots: bool, group: str) -> list[dict]:
    folder = ROOT / "results" / output_name(variant) / group
    if not (folder / "summary.json").exists():
        return []
    summary = json.loads((folder / "summary.json").read_text())
    curves = pd.read_csv(folder / "curves.csv")
    tests = pd.read_csv(folder / "tests.csv")
    curves, tests = curves[curves["label_noise"] == 0], tests[tests["label_noise"] == 0]
    rows = []
    for metric in METRICS:
        k0, oracle = (summary["noise00"][key] for key in REFERENCE[metric])
        row = {"variant": variant, "encoder": encoder, "slots": slots, "metric": metric}
        row |= {
            "n_users": summary["n_users"],
            "K": summary["K"],
            "k0": k0,
            "oracle": oracle,
            "gap": oracle - k0,
        }
        auc = curves[curves["metric"] == metric].groupby("strategy")["value"].mean()
        row |= {f"auc_{s}": auc.get(s) for s in STYLE}
        for _, t in tests[tests["metric"] == metric].iterrows():
            row |= {f"{t['hypothesis']}_diff": t["mean_diff"], f"{t['hypothesis']}_p_holm": t["p_holm"]}
        rows.append(row)
    return rows


def comparison(group: str) -> pd.DataFrame:
    rows = [r for variant, encoder, slots in ROWS for r in variant_rows(variant, encoder, slots, group)]
    return pd.DataFrame(rows).sort_values(["metric", "slots"], kind="stable", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare e5, frozen Qwen and LoRA features.")
    parser.add_argument("--group", choices=["dev", "test"], required=True)
    args = parser.parse_args()
    table = comparison(args.group)
    out = ROOT / "results" / f"encoders{lang_suffix()}{lora.load_config().results_suffix}" / args.group
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "comparison.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
