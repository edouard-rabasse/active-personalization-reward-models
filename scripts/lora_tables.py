"""LaTeX tables of the fine-tuned encoder for the report (Section 5.4 and Appendix D).

    uv run python scripts/lora_tables.py

Reads what ``compare-encoders`` wrote (``results/encoders{,_pt,_it,_fr}/{dev,test}/comparison.csv``),
the K and lambda chosen on dev (``results/shared_model*/meta.json``) and the raw p-values of the
selection runs (``results/selection*/test/tests.csv``). Writes ``report/tables/tab_lora.tex`` (English)
and ``report/tables/tab_lora_r2.tex`` (other languages), and prints the Holm correction across every
encoder-by-language run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "tables"
LANGS = {"": "English", "_pt": "Portuguese", "_it": "Italian", "_fr": "French"}
# (variant, encoder label), in table order; frozen Qwen without slots was only run in English.
VARIANTS = [
    ("base", "E5"),
    ("qwen", "Qwen (frozen)"),
    ("lora", "Qwen + LoRA"),
    ("slots", "E5"),
    ("qwen_slots", "Qwen (frozen)"),
    ("lora_slots", "Qwen + LoRA"),
]
# Column groups after the label columns: (title, sub-columns).
LEVELS = [
    (r"Top-1 (\%)", [r"$k{=}0$", "pool"]),
    (r"$\ell$", [r"$k{=}0$", "gain"]),
]
DELTA = [r"$\Delta$", r"$p_\text{Holm}$"]
ALPHA = 0.05


def folder(kind: str, variant: str, lang: str) -> Path:
    """Result folder of one variant, e.g. ``results/shared_model_lora_slots_fr``."""
    return ROOT / "results" / f"{kind}{'' if variant == 'base' else '_' + variant}{lang}"


def comparison(lang: str, group: str) -> pd.DataFrame:
    """One row per variant, both metrics side by side, plus the lambda chosen on dev."""
    df = pd.read_csv(ROOT / "results" / f"encoders{lang}" / group / "comparison.csv")
    wide = df.pivot(index="variant", columns="metric")
    wide.columns = [f"{col}_{metric}" for col, metric in wide.columns]
    wide["lam"] = [
        json.loads((folder("shared_model", v, lang) / "meta.json").read_text())["lam"] for v in wide.index
    ]
    return wide


def num(x: float, fmt: str, bold: bool = False) -> str:
    s = format(x, fmt).replace("-", "$-$")
    return rf"\textbf{{{s}}}" if bold else s


def pval(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def h1(row: pd.Series, metric: str) -> list[str]:
    """Delta and p_Holm of H1 on one metric (accuracy in %, log-likelihood in 1e-3), bold if significant."""
    scale, fmt = (100, "+.2f") if metric == "accuracy" else (1e3, "+.1f")
    p = row[f"H1_p_holm_{metric}"]
    return [num(scale * row[f"H1_diff_{metric}"], fmt, p < ALPHA), pval(p)]


def levels(row: pd.Series) -> list[str]:
    """K / lambda, top-1 accuracy at k = 0 and on the whole pool, log-likelihood at k = 0 and its gain."""
    return [
        f"{row['K_accuracy']:.0f} / {row['lam']:g}",
        f"{100 * row['k0_accuracy']:.1f}",
        f"{100 * row['oracle_accuracy']:.1f}",
        num(row["k0_log_lik"], ".3f"),
        num(1e3 * row["gap_log_lik"], "+.1f"),
    ]


def header(labels: list[str], groups: list[tuple[str, list[str]]]) -> list[str]:
    """Two header rows: group titles with their rules, then the column names."""
    titles, rules, col = ["&" * (len(labels) - 1)], [], len(labels) + 1
    for title, subs in groups:
        titles.append(rf"\multicolumn{{{len(subs)}}}{{c}}{{{title}}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + len(subs) - 1}}}")
        col += len(subs)
    names = labels + [s for _, subs in groups for s in subs]
    return [" & ".join(titles) + r" \\", "".join(rules), " & ".join(names) + r" \\"]


def tabular(spec: str, head: list[str], body: list[str]) -> str:
    return "\n".join(
        [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *head, *body, r"\bottomrule", r"\end{tabular}", ""]
    )


def english_table() -> str:
    test, dev = comparison("", "test"), comparison("", "dev")
    groups = [
        *LEVELS,
        (r"H1 top-1 (\%)", DELTA),
        (r"H1 $\ell$ ($10^{-3}$)", DELTA),
        (r"H1 $\ell$, dev", DELTA),
    ]
    labels = ["Encoder", r"$K$ / $\lambda$"]
    body = []
    for title, slots in (("Base", False), ("With slot intercepts", True)):
        body += [r"\midrule", rf"\multicolumn{{12}}{{l}}{{\emph{{{title}}}}} \\"]
        for v, enc in VARIANTS:
            if v.endswith("slots") == slots and v in test.index:
                r = test.loc[v]
                cells = [enc, *levels(r), *h1(r, "accuracy"), *h1(r, "log_lik"), *h1(dev.loc[v], "log_lik")]
                body.append(" & ".join(cells) + r" \\")
    return tabular("llrrrrrrrrrr", header(labels, groups), body)


def other_languages_table() -> str:
    groups = [*LEVELS, (r"H1 top-1 (\%)", DELTA), (r"H1 $\ell$ ($10^{-3}$)", DELTA)]
    labels = ["Language", "Slots", "Encoder", r"$K$ / $\lambda$"]
    body = []
    for lang, name in list(LANGS.items())[1:]:
        table = comparison(lang, "test")
        rows = [(v, enc) for v, enc in VARIANTS if v in table.index]
        body.append(r"\midrule")
        for i, (v, enc) in enumerate(rows):
            slots = v.endswith("slots")
            first_of_block = i == 0 or slots != rows[i - 1][0].endswith("slots")
            r = table.loc[v]
            cells = [
                rf"\multirow{{{len(rows)}}}{{*}}{{{name}}}" if i == 0 else "",
                ("yes" if slots else "no") if first_of_block else "",
                enc,
                *levels(r),
                *h1(r, "accuracy"),
                *h1(r, "log_lik"),
            ]
            body.append(" & ".join(cells) + r" \\")
    return tabular("lllrrrrrrrrr", header(labels, groups), body)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values, in the order of ``p``."""
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def holm_across_runs() -> pd.DataFrame:
    """H1 and H1b of every encoder-by-language run on test, Holm-adjusted across all runs per metric."""
    tests = []
    for lang, name in LANGS.items():
        for v, _ in VARIANTS:
            f = folder("selection", v, lang) / "test" / "tests.csv"
            if f.exists():
                t = pd.read_csv(f).query("label_noise == 0")
                tests.append(t.assign(language=name, variant=v))
    tests = pd.concat(tests, ignore_index=True)
    tests["p_all_runs"] = tests.groupby("metric")["p_value"].transform(lambda p: holm(p.to_numpy()))
    return tests


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_lora.tex").write_text(english_table())
    (OUT / "tab_lora_r2.tex").write_text(other_languages_table())
    tests = holm_across_runs()
    runs = tests.groupby(["language", "variant"]).ngroups
    print(f"{runs} runs; tests per metric: {tests.groupby('metric').size().to_dict()}")
    cols = ["language", "variant", "metric", "hypothesis", "mean_diff", "p_holm", "p_all_runs"]
    print(tests.loc[tests["p_all_runs"] < ALPHA, cols].to_string(index=False))


if __name__ == "__main__":
    main()
