"""Split tests on synthetic comparisons (no download needed)."""

import numpy as np
import pandas as pd
import pytest

from activepref import splits as S

CFG = S.SplitConfig(seed=7)


@pytest.fixture(scope="module")
def comps():
    """400 English users (plus some French rows), conversations of 1 to 4 turns, a few with 3 responses."""
    rng = np.random.default_rng(0)
    rows = []
    for a in range(400):
        country = "india" if a % 2 else "united states"
        for c in range(rng.integers(5, 40)):
            lang = "fr" if rng.random() < 0.05 else "en"
            for t in range(1, rng.integers(1, 5) + 1):
                rows.append(
                    {
                        "comparison_id": f"{a}{c:03d}-{t}",
                        "conversation_id": f"{a}{c:03d}",
                        "annotator_id": f"u{a}",
                        "lang": lang,
                        "country": country,
                        "n_responses": 3 if rng.random() < 0.02 else 4,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def split(comps):
    return S.make_splits(comps, CFG)


def test_only_english_four_response_comparisons(comps, split):
    usable = comps[(comps["lang"] == "en") & (comps["n_responses"] == 4)]
    assert sorted(split.comparisons["comparison_id"]) == sorted(usable["comparison_id"])
    assert split.comparisons["comparison_id"].is_unique


def test_each_annotator_in_exactly_one_group(split):
    ann, comps = split
    assert ann["annotator_id"].is_unique
    assert (comps.groupby("annotator_id")["group"].nunique() == 1).all()
    groups = comps.drop_duplicates("annotator_id").set_index("annotator_id")["group"]
    assert groups.equals(ann.set_index("annotator_id")["group"].loc[groups.index])


def test_group_sizes_near_config(split):
    share = split.annotators["group"].value_counts(normalize=True)
    for g in S.GROUPS:
        assert abs(share[g] - getattr(CFG, g)) < 0.06
    # Every country gets every group.
    assert split.annotators.groupby("country")["group"].nunique().eq(3).all()


def test_no_conversation_on_both_sides(split):
    comps = split.comparisons
    assert (comps.groupby("conversation_id")["role"].nunique(dropna=False) == 1).all()
    assert (comps.groupby("conversation_id")["annotator_id"].nunique() == 1).all()


def test_roles_only_for_held_out_users(split):
    comps = split.comparisons
    assert comps.loc[comps["group"] == "train", "role"].isna().all()
    assert comps.loc[comps["group"] != "train", "role"].notna().all()


def test_pool_holds_about_half(split):
    ann = split.annotators[split.annotators["group"] != "train"]
    n = ann["n_pool"] + ann["n_test"]
    assert (n == ann["n_comparisons"]).all()
    # The pool stops at the first conversation that reaches half, and a conversation has at most 4 turns.
    assert (ann["n_pool"] >= n / 2).all()
    assert (ann["n_pool"] - 4 < n / 2).all()


def test_counts_and_eligibility(split):
    ann, comps = split
    counts = pd.crosstab(comps["annotator_id"], comps["role"])
    held = ann[ann["group"] != "train"].set_index("annotator_id")
    assert (held["n_pool"] == counts.loc[held.index, "pool"]).all()
    assert (held["n_test"] == counts.loc[held.index, "test"]).all()
    elig = ann[ann["eligible"]]
    assert len(elig) > 0
    assert (elig["n_pool"] >= CFG.min_per_side).all() and (elig["n_test"] >= CFG.min_per_side).all()
    assert (elig["group"] != "train").all()
    # Ineligible held-out users are kept, not dropped.
    assert (~ann.loc[ann["group"] != "train", "eligible"]).any()


def test_deterministic(comps, split):
    again = S.make_splits(comps, CFG)
    pd.testing.assert_frame_equal(split.annotators, again.annotators)
    pd.testing.assert_frame_equal(split.comparisons, again.comparisons)


def test_independent_of_row_order(comps, split):
    shuffled = S.make_splits(comps.sample(frac=1, random_state=1), CFG)
    pd.testing.assert_frame_equal(split.annotators, shuffled.annotators)
    pd.testing.assert_frame_equal(split.comparisons, shuffled.comparisons)


def test_independent_of_other_annotators(comps, split):
    """Dropping half of the annotators changes nothing for the others."""
    keep = comps["annotator_id"].isin([f"u{a}" for a in range(0, 400, 2)])
    sub = S.make_splits(comps[keep], CFG)
    full = split.comparisons.set_index("comparison_id").loc[sub.comparisons["comparison_id"]].reset_index()
    pd.testing.assert_frame_equal(sub.comparisons, full)


def test_seed_changes_split(comps, split):
    other = S.make_splits(comps, S.SplitConfig(seed=8))
    assert not other.annotators["group"].equals(split.annotators["group"])


def test_config_file_loads():
    cfg = S.load_config()
    assert cfg.lang == "en" and np.isclose(cfg.train + cfg.dev + cfg.test, 1)


def test_bad_fractions_rejected():
    with pytest.raises(ValueError, match="must be 1"):
        S.SplitConfig(seed=1, train=0.8, dev=0.1, test=0.2)


@pytest.mark.parametrize("lang", S.LANGS)
def test_every_language_has_its_own_config(lang):
    path = S.config_path(lang)
    assert path.exists()
    assert S.load_config(path).lang == lang
    assert (path == S.CONFIG_PATH) == (lang == "en")  # English keeps configs/splits.toml


def test_other_languages_share_the_english_settings():
    en = S.load_config(S.CONFIG_PATH)
    for lang in S.LANGS:
        cfg = S.load_config(S.config_path(lang))
        assert (cfg.seed, cfg.train, cfg.dev, cfg.test, cfg.min_per_side) == (
            en.seed,
            en.train,
            en.dev,
            en.test,
            en.min_per_side,
        )


def test_unknown_language_is_refused():
    with pytest.raises(ValueError, match="No split config"):
        S.config_path("de")


def test_load_splits_uses_the_language_config(monkeypatch):
    seen = []
    monkeypatch.setattr(S, "load_comparisons", lambda lang, columns: seen.append(lang) or pd.DataFrame())
    monkeypatch.setattr(S, "make_splits", lambda comps, cfg: cfg)
    assert S.load_splits(lang="fr").lang == "fr"
    assert S.load_splits().lang == "en"
    assert seen == ["fr", "en"]
