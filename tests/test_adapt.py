"""Adaptation and question selection, checked on synthetic users whose true weights are known."""

import numpy as np
import pytest

from activepref.adapt import (
    Prior,
    choice_probs,
    fisher_info,
    log_likelihood,
    map_estimate,
    posterior_precision,
    top1_accuracy,
)
from activepref.selection import (
    LabelOracle,
    QuestionSet,
    bald,
    d_optimal,
    disagreement_scores,
    fixed_questionnaire,
    mutual_information,
    random,
    run_replay,
    uncertainty,
)
from activepref.synthetic import make_population

K = 4


@pytest.fixture(scope="module")
def pop():
    """300 users with 100 questions each: 200 "train" users give the prior, 100 are new users."""
    return make_population(np.random.default_rng(0), n_users=300, n_questions=100, K=K)


@pytest.fixture(scope="module")
def prior(pop):
    return Prior.from_weights(pop.W[:200])


def _numerical_hessian(f, w, h=1e-4):
    eye = np.eye(len(w)) * h
    return np.array(
        [
            [(f(w + a + b) - f(w + a - b) - f(w - a + b) + f(w - a - b)) / (4 * h * h) for b in eye]
            for a in eye
        ]
    )


# --------------------------------------------------------------------------------------------------
# Choice model
# --------------------------------------------------------------------------------------------------


def test_probs_sum_to_one_and_ignore_missing_candidates():
    rng = np.random.default_rng(1)
    Z, w = rng.standard_normal((5, 4, K)), rng.standard_normal(K)
    mask = np.ones((5, 4), dtype=bool)
    mask[0, 3] = mask[1, 2:] = False
    Z[~mask] = np.nan  # missing candidates may be stored as NaN
    p = choice_probs(w, Z, mask)
    assert np.allclose(p.sum(axis=1), 1)
    assert (p[~mask] == 0).all()
    # A stack of weight vectors gives one row of probabilities per vector.
    stack = choice_probs(np.stack([w, 2 * w]), Z, mask)
    assert stack.shape == (2, 5, 4) and np.allclose(stack[0], p)


def test_fisher_info_is_minus_the_hessian_of_the_log_likelihood():
    rng = np.random.default_rng(2)
    Z, w = rng.standard_normal((6, 4, K)), rng.standard_normal(K)
    mask = np.ones((6, 4), dtype=bool)
    mask[0, 3] = False
    for chosen in (np.zeros(6, dtype=int), np.array([1, 2, 0, 3, 1, 2])):  # whatever the answers
        hess = _numerical_hessian(lambda v, c=chosen: log_likelihood(v, Z, c, mask), w)
        assert np.allclose(fisher_info(w, Z, mask).sum(axis=0), -hess, atol=1e-5)


def test_offset_shifts_logits_and_keeps_fisher_equal_to_minus_hessian():
    rng = np.random.default_rng(12)
    Z, w = rng.standard_normal((6, 4, K)), rng.standard_normal(K)
    b = np.array([0.5, 0.0, -0.2, -0.3])
    p = choice_probs(w, Z, offset=b)
    expected = np.exp(Z @ w + b) / np.exp(Z @ w + b).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(p, expected)
    np.testing.assert_allclose(choice_probs(w, Z, offset=b + 3.0), p)  # only differences matter
    chosen = np.array([1, 2, 0, 3, 1, 2])
    hess = _numerical_hessian(lambda v: log_likelihood(v, Z, chosen, offset=b), w)
    assert np.allclose(fisher_info(w, Z, offset=b).sum(axis=0), -hess, atol=1e-5)
    best = (Z @ w + b).argmax(axis=1)
    assert top1_accuracy(w, Z, best, offset=b) == 1.0


def test_replay_uses_the_question_set_offsets():
    """With a strong position bias, MAP must account for it: ignoring it biases the estimate."""
    b = np.array([1.5, 0.0, -0.5, -1.0])
    biased = make_population(np.random.default_rng(13), n_users=201, n_questions=400, K=K, b=b)
    prior = Prior.from_weights(biased.W[:200])
    u = 200
    with_b = biased.questions(u)
    without_b = QuestionSet(with_b.ids, with_b.Z, with_b.mask)
    w_true = biased.W[u]
    err_b = np.linalg.norm(map_estimate(with_b.Z, biased.chosen[u], prior, offset=with_b.offset) - w_true)
    err_0 = np.linalg.norm(map_estimate(without_b.Z, biased.chosen[u], prior) - w_true)
    assert err_b < err_0
    result = run_replay(with_b, LabelOracle(biased.chosen[u]), prior, d_optimal, k_max=5)
    expected = map_estimate(with_b.Z[result.asked], result.answers, prior, offset=with_b.offset[result.asked])
    np.testing.assert_allclose(result.W[-1], expected, atol=1e-6)


def test_pairwise_d_optimal_gain_matches_closed_form():
    # With two candidates, I_q = p(1-p) d d^T and the gain is log(1 + p(1-p) d^T Lambda^-1 d).
    rng = np.random.default_rng(3)
    Z, w = rng.standard_normal((1, 4, K)), rng.standard_normal(K)
    mask = np.array([[True, True, False, False]])
    root = rng.standard_normal((K, K))
    precision = root @ root.T + np.eye(K)
    p = choice_probs(w, Z, mask)[0, 0]
    d = Z[0, 0] - Z[0, 1]
    gain = np.linalg.slogdet(precision + fisher_info(w, Z, mask)[0])[1] - np.linalg.slogdet(precision)[1]
    assert np.isclose(gain, np.log1p(p * (1 - p) * d @ np.linalg.solve(precision, d)))


# --------------------------------------------------------------------------------------------------
# MAP estimation
# --------------------------------------------------------------------------------------------------


def test_map_without_answers_is_the_prior_mean(prior):
    assert np.array_equal(map_estimate(np.empty((0, 4, K)), np.empty(0, dtype=int), prior), prior.mean)


def test_map_is_a_stationary_point_of_the_log_posterior(pop, prior):
    q, chosen = pop.questions(200), pop.chosen[200]
    w_hat = map_estimate(q.Z, chosen, prior)

    def log_posterior(w):
        d = w - prior.mean
        return log_likelihood(w, q.Z, chosen) - 0.5 * d @ prior.precision @ d

    h = 1e-5
    grad = [(log_posterior(w_hat + e) - log_posterior(w_hat - e)) / (2 * h) for e in np.eye(K) * h]
    assert np.allclose(grad, 0, atol=1e-5)
    # Same optimum from a far-away start.
    assert np.allclose(map_estimate(q.Z, chosen, prior, w0=w_hat + 20), w_hat, atol=1e-6)


def test_map_recovers_the_true_weights_with_enough_answers(prior):
    big = make_population(np.random.default_rng(4), n_users=1, n_questions=5000, K=K)
    q, w_true = big.questions(0), big.W[0]
    errors = [np.linalg.norm(map_estimate(q.Z[:n], big.chosen[0, :n], prior) - w_true) for n in (10, 5000)]
    assert errors[1] < 0.15 and errors[1] < errors[0] / 3


def test_results_do_not_depend_on_the_basis_of_the_shared_model(pop, prior):
    # z -> M z and w -> M^-T w is the same model: same estimate (transformed), same questions asked.
    M = np.random.default_rng(5).standard_normal((K, K)) + 2 * np.eye(K)
    M_inv_T = np.linalg.inv(M).T
    q = pop.questions(200, slice(0, 50))
    q2 = QuestionSet(q.ids, q.Z @ M.T, q.mask)
    prior2 = Prior.from_weights(pop.W[:200] @ M_inv_T.T)
    chosen = pop.chosen[200, :50]
    w_hat = map_estimate(q.Z, chosen, prior)
    assert np.allclose(map_estimate(q2.Z, chosen, prior2), M_inv_T @ w_hat, atol=1e-6)
    r1 = run_replay(q, LabelOracle(chosen), prior, d_optimal, k_max=10)
    r2 = run_replay(q2, LabelOracle(chosen), prior2, d_optimal, k_max=10)
    assert np.array_equal(r1.asked, r2.asked)


# --------------------------------------------------------------------------------------------------
# Selection and replay
# --------------------------------------------------------------------------------------------------


def test_bald_is_zero_under_agreement_and_log_c_under_confident_disagreement():
    agree = np.tile([0.7, 0.1, 0.1, 0.1], (8, 3, 1))
    assert np.allclose(bald(agree), 0)
    split = np.tile(np.eye(4)[:, None, :], (2, 3, 1))  # each voter certain, votes spread evenly
    assert np.allclose(bald(split), np.log(4))


def test_question_set_projects_embeddings_and_rejects_bad_input():
    rng = np.random.default_rng(6)
    E, A = rng.standard_normal((3, 4, 16)).astype(np.float16), rng.standard_normal((K, 16))
    mask = np.ones((3, 4), dtype=bool)
    mask[2, 3] = False
    E[2, 3] = np.nan
    q = QuestionSet.from_embeddings(["a", "b", "c"], E, A, mask)
    assert q.Z.shape == (3, 4, K) and q.Z.dtype == np.float64
    assert np.allclose(q.Z[0, 1], A @ E[0, 1].astype(np.float64)) and (q.Z[2, 3] == 0).all()
    with pytest.raises(ValueError, match="Non-finite"):
        QuestionSet(["a"], np.full((1, 4, K), np.nan), np.ones((1, 4), dtype=bool))
    with pytest.raises(ValueError, match="Inconsistent"):
        QuestionSet(["a", "b"], np.zeros((1, 4, K)), np.ones((1, 4), dtype=bool))


def test_oracle_reveals_each_answer_once():
    oracle = LabelOracle([2, 0, 3])
    assert oracle.reveal(1) == 0 and oracle.asked == [1]
    with pytest.raises(ValueError, match="already asked"):
        oracle.reveal(1)


@pytest.mark.parametrize("strategy", [random, uncertainty, d_optimal, mutual_information(64)])
def test_replay_asks_distinct_questions_and_only_uses_their_answers(pop, prior, strategy):
    q, chosen = pop.questions(201, slice(0, 50)), pop.chosen[201, :50]
    oracle = LabelOracle(chosen)
    result = run_replay(q, oracle, prior, strategy, k_max=10, rng=np.random.default_rng(0))
    assert len(set(result.asked)) == 10 and oracle.asked == result.asked.tolist()
    assert np.array_equal(result.answers, chosen[result.asked])
    assert result.W.shape == (11, K) and np.array_equal(result.W[0], prior.mean)
    # The estimate after k questions is the MAP on exactly those k answers.
    for k in (1, 5, 10):
        expected = map_estimate(q.Z[result.asked[:k]], result.answers[:k], prior)
        assert np.allclose(result.W[k], expected, atol=1e-6)
    # Changing the answers of questions that were never asked changes nothing.
    other = chosen.copy()
    unasked = np.setdiff1d(np.arange(50), result.asked)
    other[unasked] = (other[unasked] + 1) % 4
    again = run_replay(q, LabelOracle(other), prior, strategy, k_max=10, rng=np.random.default_rng(0))
    assert np.array_equal(again.asked, result.asked) and np.allclose(again.W, result.W)


def test_random_depends_on_the_seed_only(pop, prior):
    q, chosen = pop.questions(202, slice(0, 50)), pop.chosen[202, :50]
    runs = [
        run_replay(q, LabelOracle(chosen), prior, random, rng=np.random.default_rng(s)).asked
        for s in (0, 0, 1)
    ]
    assert np.array_equal(runs[0], runs[1]) and not np.array_equal(runs[0], runs[2])


def test_fixed_questionnaire_follows_its_frozen_ranking(pop, prior):
    q, chosen = pop.questions(203, slice(0, 50)), pop.chosen[203, :50]
    scores = disagreement_scores(pop.W[:200], q)
    assert scores.shape == (50,) and (scores >= 0).all()
    result = run_replay(q, LabelOracle(chosen), prior, fixed_questionnaire(scores), k_max=10)
    assert np.array_equal(result.asked, np.argsort(-scores, kind="stable")[:10])


def test_replay_rejects_a_budget_larger_than_the_pool(pop, prior):
    q = pop.questions(204, slice(0, 5))
    with pytest.raises(ValueError, match="exceeds the pool"):
        run_replay(q, LabelOracle(pop.chosen[204, :5]), prior, random, k_max=6)


def test_d_optimal_learns_the_weights_faster_than_random(pop, prior):
    # On data drawn from the model itself, over 100 new users with a pool of 50 questions each.
    errors = {"d_optimal": [], "random": []}
    accuracy = {"d_optimal": [], "random": []}
    for u in range(200, 300):
        pool, test = pop.questions(u, slice(0, 50)), pop.questions(u, slice(50, 100))
        for name, strategy in (("d_optimal", d_optimal), ("random", random)):
            oracle = LabelOracle(pop.chosen[u, :50])
            result = run_replay(pool, oracle, prior, strategy, k_max=10, rng=np.random.default_rng(u))
            d = result.W - pop.W[u]
            errors[name].append(np.einsum("tk,kl,tl->t", d, prior.precision, d))
            accuracy[name].append(top1_accuracy(result.W, test.Z, pop.chosen[u, 50:]))
            # D-optimal maximizes the determinant of the posterior precision one step at a time.
            final = posterior_precision(result.W[-1], pool.Z[result.asked], prior)
            errors.setdefault(name + "_logdet", []).append(np.linalg.slogdet(final)[1])
    err = {k: np.mean(v, axis=0) for k, v in errors.items()}
    assert err["d_optimal_logdet"] > err["random_logdet"]
    assert err["d_optimal"][5] < err["random"][5] and err["d_optimal"][10] < err["random"][10]
    assert np.mean(accuracy["d_optimal"]) > np.mean(accuracy["random"])
