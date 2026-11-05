"""Reshaping tests on a tiny hand-written CSV with the real header (no download needed)."""

import csv

import pandas as pd
import pytest

from activepref import data as D


def _row(conv, ann, lang="en", country="united states", age="18-34", turns=()):
    """A raw CSV row. `turns` is a list of (prompt, [a, b, c, d], preferred, feedback)."""
    r = dict.fromkeys(D.EXPECTED_COLUMNS, "")
    r.update(
        conversation_id=conv,
        annotator_id=ann,
        wave="1",
        assigned_lang=lang,
        is_pregenerated_first_prompt="True",
        annotator_age=age,
        annotator_country=country,
        in_balanced_subset="False",
        in_balanced_subset_10="True",
    )
    for name, (prompt, responses, preferred, feedback) in zip(D.TURNS, turns, strict=False):
        r[f"{name}_turn_prompt"] = prompt
        for x, text in zip(D.LETTERS, responses, strict=True):
            r[f"{name}_turn_response_{x}"] = text
        r[f"{name}_turn_preferred_response"] = preferred
        r[f"{name}_turn_feedback"] = feedback
    return r


FOUR = ["A1", "B1", "C1", "D1"]


@pytest.fixture
def raw_csv(tmp_path):
    rows = [
        # Two turns; the first response spans several lines, as in the real data.
        _row(
            "100",
            "7",
            turns=[
                ("p1", ["line 1\nline 2, with comma", *FOUR[1:]], "response_c", ""),
                ("p2", FOUR, "response_a", "because"),
            ],
        ),
        # One answered turn, then a turn with a prompt but no recorded choice (must be dropped).
        _row("200", "7", turns=[("q1", FOUR, "response_d", ""), ("q2", FOUR, "", "")]),
        # Another annotator, French, one turn with only three non-empty responses.
        _row("300", "8", lang="fr", country="france", turns=[("r1", ["x", "y", "", "z"], "response_b", "")]),
        # Same annotator 7, but a different age answer: inconsistent demographics.
        _row("400", "7", age="35-45", turns=[("s1", FOUR, "response_a", "")]),
    ]
    path = tmp_path / "ca.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=D.EXPECTED_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def test_read_raw_keeps_multiline_values(raw_csv):
    raw = D.read_raw(raw_csv)
    assert len(raw) == 4
    assert raw.loc[0, "first_turn_response_a"] == "line 1\nline 2, with comma"
    assert raw["conversation_id"].tolist() == ["100", "200", "300", "400"]  # IDs stay strings


def test_read_raw_rejects_unexpected_header(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("conversation_id,something_else\n1,2\n")
    with pytest.raises(ValueError, match="Unexpected CSV header"):
        D.read_raw(path)


def test_to_comparisons(raw_csv):
    comps = D.to_comparisons(D.read_raw(raw_csv)).set_index("comparison_id")
    # 2 + 1 + 1 + 1 answered turns; the unanswered second turn of conversation 200 is gone.
    assert sorted(comps.index) == ["100-1", "100-2", "200-1", "300-1", "400-1"]
    assert comps.loc["100-1", "chosen"] == 2  # response_c
    assert comps.loc["100-2", "chosen"] == 0  # response_a
    assert comps.loc["200-1", "chosen"] == 3  # response_d
    assert comps.loc["100-2", "turn"] == 2
    assert comps.loc["100-2", "prompt"] == "p2"
    assert comps.loc["100-2", "feedback"] == "because"
    assert pd.isna(comps.loc["100-1", "feedback"])
    assert comps.loc["300-1", "lang"] == "fr"
    assert comps.loc["300-1", "country"] == "france"
    assert comps.loc["300-1", "n_responses"] == 3
    assert pd.isna(comps.loc["300-1", "response_c"])
    assert comps.loc["100-1", "n_responses"] == 4
    assert comps["is_pregenerated_first_prompt"].all()
    # The chosen index points at the chosen text.
    row = comps.loc["100-1"]
    assert row[D.RESPONSE_COLS[row["chosen"]]] == "C1"


def test_to_comparisons_rejects_unknown_preference(raw_csv):
    raw = D.read_raw(raw_csv)
    raw.loc[0, "first_turn_preferred_response"] = "response_e"
    with pytest.raises(ValueError, match="preferred_response"):
        D.to_comparisons(raw)


def test_to_comparisons_rejects_empty_chosen_response(raw_csv):
    raw = D.read_raw(raw_csv)
    raw.loc[2, "first_turn_preferred_response"] = "response_c"  # the empty one
    with pytest.raises(ValueError, match="empty chosen response"):
        D.to_comparisons(raw)


def test_to_annotators(raw_csv):
    ann = D.to_annotators(D.read_raw(raw_csv)).set_index("annotator_id")
    assert sorted(ann.index) == ["7", "8"]
    assert ann.loc["8", "country"] == "france"
    # Annotator 7 answered 18-34 twice and 35-45 once: majority wins, and the row is flagged.
    assert ann.loc["7", "age"] == "18-34"
    assert ann.loc["7", "demographics_inconsistent"]
    assert not ann.loc["8", "demographics_inconsistent"]
    assert pd.isna(ann.loc["8", "gender"])


def test_load_round_trip(raw_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIVEPREF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(D, "download_raw", lambda: raw_csv)
    assert len(D.load_comparisons()) == 5
    en = D.load_comparisons(lang="en", columns=["comparison_id", "lang"])
    assert len(en) == 4 and list(en.columns) == ["comparison_id", "lang"]
    assert len(D.load_annotators()) == 2
