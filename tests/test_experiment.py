"""The experiment runner and the pre-specified statistics, on synthetic users."""

import numpy as np
import pandas as pd
import pytest

from activepref.adapt import Prior, choice_probs
from activepref.experiment import USER_COLUMNS, flip_labels, run_experiment, selector_agreement
from activepref.run_selection import DESCRIPTIVE_CONTRASTS, analyze, plot_curves
from activepref.selection import LabelOracle, d_optimal, run_replay, shadow
from activepref.stats import PRIMARY_CONTRASTS, compare, holm, mean_curves, paired_test, user_auc
from activepref.synthetic import make_population

STRATEGIES = {"random", "uncertainty", "d_optimal", "mutual_information", "disagreement"}


@pytest.fixture(scope="module")
def setup():
    pop = make_population(np.random.default_rng(0), n_users=60, n_questions=60, K=4)
    W_train = pop.W[:40]
    users = [pop.user(u, n_pool=30) for u in range(40, 60)]
    return users, Prior.from_weights(W_train), W_train


@pytest.fixture(scope="module")
def run(setup):
    users, prior, W_train = setup
    return run_experiment(users, prior, W_train, mi_samples=64)


# --------------------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------------------


def test_results_have_one_row_per_user_strategy_seed_and_k(run):
    results, per_user = run
    assert set(results["strategy"]) == STRATEGIES
    runs = results.groupby(["user_id", "strategy"])["seed"].nunique().unstack()
    assert (runs["random"] == 5).all() and (runs.drop(columns="random") == 1).all().all()
    assert len(results) == 20 * (5 + 4) * 11
    assert not results.duplicated(["user_id", "strategy", "seed", "k"]).any()
    assert results["accuracy"].between(0, 1).all()
    assert list(per_user.columns) == USER_COLUMNS
    assert (per_user["n_pool"] == 30).all() and (per_user["n_test"] == 30).all()


def test_before_any_question_every_strategy_equals_no_adaptation(run):
    results, per_user = run
    start = results[results["k"] == 0].merge(per_user, on="user_id")
    assert np.allclose(start["accuracy"], start["no_adaptation"])
    assert np.allclose(start["log_lik"], start["no_adaptation_log_lik"])
    assert start["asked"].isna().all()


def test_log_likelihood_is_per_comparison_and_improves_with_the_whole_pool(setup, run):
    users, prior, _ = setup
    results, per_user = run
    # Per comparison: for the first user, recompute it from the choice probabilities.
    u = users[0]
    p = choice_probs(prior.mean, u.test.Z)[np.arange(len(u.test)), u.test_chosen]
    assert per_user["no_adaptation_log_lik"][0] == pytest.approx(np.log(p).mean())
    assert (results["log_lik"] < 0).all()
    # On data drawn from the model, learning from the whole pool beats not adapting, on average.
    assert per_user["oracle_log_lik"].mean() > per_user["no_adaptation_log_lik"].mean()


def test_each_run_asks_ten_distinct_questions_from_the_pool(run):
    results, _ = run
    asked = results[results["k"] >= 1].groupby(["user_id", "strategy", "seed"])["asked"]
    assert (asked.nunique() == 10).all()
    assert results.loc[results["k"] >= 1, "asked"].between(0, 29).all()


def test_runs_are_reproducible_and_independent_of_the_other_users(setup, run):
    users, prior, W_train = setup
    results, _ = run
    again, _ = run_experiment(users, prior, W_train, mi_samples=64)
    pd.testing.assert_frame_equal(results, again)
    alone, _ = run_experiment(users[7:8], prior, W_train, mi_samples=64)
    same_user = results[results["user_id"] == users[7].user_id].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, same_user)
    other_seed, _ = run_experiment(users, prior, W_train, mi_samples=64, seed=1)
    assert not results["asked"].equals(other_seed["asked"])


def test_flip_labels_changes_exactly_the_requested_share():
    rng = np.random.default_rng(0)
    chosen = rng.integers(0, 4, size=40)
    mask = np.ones((40, 4), dtype=bool)
    mask[:10, 3] = False
    chosen[:10] = rng.integers(0, 3, size=10)
    flipped = flip_labels(chosen, mask, 0.2, np.random.default_rng(1))
    assert (flipped != chosen).sum() == 8
    assert mask[np.arange(40), flipped].all()  # never a missing candidate
    assert np.array_equal(flip_labels(chosen, mask, 0.0, np.random.default_rng(1)), chosen)
    # Over many draws, each of the three other answers is used.
    many = flip_labels(np.zeros(3000, dtype=int), np.ones((3000, 4), dtype=bool), 1.0, rng)
    assert set(many) == {1, 2, 3} and np.bincount(many)[1:].min() > 900


def test_label_noise_corrupts_the_pool_and_not_the_test_set(setup, run):
    users, prior, W_train = setup
    clean, clean_users = run
    noisy, noisy_users = run_experiment(users, prior, W_train, mi_samples=64, label_noise=0.2)
    # Test labels untouched: the accuracy before any question is unchanged.
    assert np.array_equal(noisy_users["no_adaptation"], clean_users["no_adaptation"])
    # The pool answers changed, so the estimates after the questions did too.
    assert not np.allclose(noisy_users["oracle"], clean_users["oracle"])
    assert not np.allclose(noisy["accuracy"], clean["accuracy"])


# --------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------


def test_user_auc_averages_k_from_one_then_seeds():
    rows = [("u", "random", s, k, acc) for s, curve in enumerate([[0.9, 0.2, 0.4], [0.9, 0.4, 0.6]])
            for k, acc in enumerate(curve)]  # fmt: skip
    rows += [("u", "d_optimal", 0, k, acc) for k, acc in enumerate([0.9, 0.5, 0.7])]
    results = pd.DataFrame(rows, columns=["user_id", "strategy", "seed", "k", "accuracy"])
    auc = user_auc(results)
    assert auc.loc["u", "random"] == pytest.approx(0.4)  # mean of 0.3 and 0.5; k = 0 ignored
    assert auc.loc["u", "d_optimal"] == pytest.approx(0.6)
    curves = mean_curves(results)
    # The same summaries work on any metric column.
    by_metric = user_auc(results.assign(log_lik=-results["accuracy"]), "log_lik")
    assert by_metric.loc["u", "random"] == pytest.approx(-0.4)
    assert curves.loc[1, "random"] == pytest.approx(0.3) and curves.loc[0, "d_optimal"] == pytest.approx(0.9)


def test_holm_adjustment():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])
    assert np.allclose(holm([0.02]), [0.02])


def test_paired_test_detects_a_shift_and_handles_no_difference():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.4, 0.6, size=80)
    shifted = paired_test(base + 0.03 + rng.normal(0, 0.02, size=80), base)
    assert shifted["p_value"] < 1e-6 and shifted["n_users"] == 80
    assert 0 < shifted["ci_low"] < shifted["mean_diff"] < shifted["ci_high"] < 0.06
    same = paired_test(base, base)
    assert same["p_value"] == 1.0 and same["mean_diff"] == 0.0
    noise = paired_test(base + rng.normal(0, 0.02, size=80), base)
    assert noise["ci_low"] < 0 < noise["ci_high"]


def test_compare_reports_the_primary_family(run):
    results, _ = run
    auc = user_auc(results)
    assert set(auc.columns) == STRATEGIES and len(auc) == 20
    table = compare(auc, n_boot=500)
    assert list(table["hypothesis"]) == [name for name, _, _ in PRIMARY_CONTRASTS] == ["H1", "H1b"]
    assert (table["p_holm"] >= table["p_value"]).all() and (table["n_users"] == 20).all()
    assert np.allclose(table["mean_diff"], table["mean_strategy"] - table["mean_reference"])
    assert (table["reject"] == (table["p_holm"] < 0.05)).all()


# --------------------------------------------------------------------------------------------------
# D-optimal against mutual information, and the run script's tables
# --------------------------------------------------------------------------------------------------


def test_selector_agreement_shadows_d_optimal_without_changing_its_run(setup):
    users, prior, _ = setup
    table = selector_agreement(users, prior, mi_samples=64)
    assert len(table) == 20 * 10 and set(table["k"]) == set(range(10))
    assert table["rank_corr"].between(-1, 1).all() and table["same_question"].isin([True, False]).all()
    # The two scores measure nearly the same thing, so they rank the questions alike.
    assert table["rank_corr"].mean() > 0.5
    # A strategy shadowed by itself always agrees with itself, and asks what it asks alone.
    u = users[0]
    log = []
    alone = run_replay(u.pool, LabelOracle(u.pool_chosen), prior, d_optimal)
    twin = run_replay(u.pool, LabelOracle(u.pool_chosen), prior, shadow(d_optimal, d_optimal, log))
    assert np.array_equal(alone.asked, twin.asked)
    assert [k for k, _, _ in log] == list(range(10)) and all(same for _, same, _ in log)
    assert np.allclose([corr for _, _, corr in log], 1)


def test_analyze_gives_curves_tests_and_descriptive_contrasts_for_both_metrics(run):
    results, _ = run
    curves, tests, extra = analyze(results, 0.1)
    assert len(curves) == 2 * 5 * 11 and set(curves["metric"]) == {"accuracy", "log_lik"}
    assert list(tests["hypothesis"]) == ["H1", "H1b"] * 2 and (tests["label_noise"] == 0.1).all()
    assert len(extra) == 2 * len(DESCRIPTIVE_CONTRASTS) and "p_holm" not in extra and "reject" not in extra
    start = curves[curves["k"] == 0].groupby("metric")["value"].nunique()
    assert (start == 1).all()  # before any question, every strategy is at the same point


def test_plot_curves_writes_both_files(run, tmp_path):
    results, per_user = run
    curves, _, _ = analyze(results, 0.0)
    reference = per_user.drop(columns=["user_id", "n_pool", "n_test"]).mean().to_dict()
    plot_curves(curves, reference, len(per_user), "dev", tmp_path / "curves")
    assert (tmp_path / "curves.png").stat().st_size > 10_000 and (tmp_path / "curves.pdf").exists()


def test_outputs_per_language():
    from activepref.run_selection import output_name

    assert output_name("base") == "selection" and output_name("slots") == "selection_slots"
    assert output_name("slots", "hi") == "hi/selection_slots"
