"""Shared factor model fit, checked on synthetic users drawn from the model itself."""

import numpy as np
import pytest
import torch

from activepref.adapt import choice_probs, log_likelihood
from activepref.factor_model import _minimize, center, fit_factor_model, fit_linear, fix_basis
from activepref.synthetic import make_population

K, N_USERS, N_FIT = 2, 150, 60


@pytest.fixture(scope="module")
def pop():
    return make_population(np.random.default_rng(0), n_users=N_USERS, n_questions=N_FIT + 20, K=K, d=16)


def _flat(pop, rows):
    """All users' comparisons ``rows`` stacked, with the index of the user who answered each."""
    E = pop.E[:, rows].reshape(-1, *pop.E.shape[2:])
    chosen = pop.chosen[:, rows].reshape(-1)
    user = np.repeat(np.arange(N_USERS), pop.E[:, rows].shape[1])
    return E, chosen, user


@pytest.fixture(scope="module")
def fit(pop):
    E, chosen, user = _flat(pop, slice(0, N_FIT))
    return fit_factor_model(E, chosen, user, K, lam=1.0, device="cpu")


def _heldout_ll(pop, A, W):
    """Mean log-likelihood of each user's last 20 answers under weights ``W`` and features ``A e``."""
    rows = slice(N_FIT, None)
    lls = [log_likelihood(W[u], pop.E[u, rows] @ A.T, pop.chosen[u, rows]) for u in range(N_USERS)]
    return np.sum(lls) / (N_USERS * 20)


def test_fit_converges(fit):
    assert fit.info.converged and fit.A.shape == (K, 16) and fit.W.shape == (N_USERS, K)


def test_fit_predicts_heldout_answers_almost_as_well_as_the_truth(pop, fit):
    truth = _heldout_ll(pop, pop.A, pop.W)
    no_personalization = _heldout_ll(pop, fit.A, np.tile(fit.W.mean(axis=0), (N_USERS, 1)))
    fitted = _heldout_ll(pop, fit.A, fit.W)
    assert fitted > no_personalization + 0.05
    assert fitted > truth - 0.1


def test_basis_is_fixed(fit):
    np.testing.assert_allclose(fit.A @ fit.A.T, np.eye(K), atol=1e-10)
    cov = np.cov(fit.W, rowvar=False)
    np.testing.assert_allclose(cov, np.diag(np.diag(cov)), atol=1e-8 * cov.max())
    assert np.all(np.diff(np.diag(cov)) <= 0) and np.all(fit.W.mean(axis=0) >= 0)


def test_fix_basis_keeps_every_reward():
    rng = np.random.default_rng(1)
    A, W = rng.standard_normal((3, 10)), rng.standard_normal((50, 3))
    A2, W2 = fix_basis(A, W)
    np.testing.assert_allclose(W2 @ A2, W @ A, atol=1e-10)


def test_centering_does_not_change_probabilities(pop):
    E, A, w = pop.E[0], pop.A, pop.W[0]
    np.testing.assert_allclose(choice_probs(w, center(E) @ A.T), choice_probs(w, E @ A.T), atol=1e-12)


def test_fit_is_deterministic(pop, fit):
    E, chosen, user = _flat(pop, slice(0, N_FIT))
    again = fit_factor_model(E, chosen, user, K, lam=1.0, device="cpu")
    np.testing.assert_array_equal(again.A, fit.A)
    np.testing.assert_array_equal(again.W, fit.W)


def _relative_spread(W):
    """Share of the weights' size that differs between users, in [0, 1]."""
    return np.linalg.norm(W - W.mean(axis=0)) / np.linalg.norm(W)


def test_penalty_pulls_users_together_without_diverging(pop, fit):
    E, chosen, user = _flat(pop, slice(0, N_FIT))
    strong = fit_factor_model(E, chosen, user, K, lam=30.0, device="cpu")
    assert strong.info.converged and _relative_spread(strong.W) < _relative_spread(fit.W)
    huge = fit_factor_model(E, chosen, user, K, lam=1e5, device="cpu")
    assert huge.info.converged and np.abs(huge.W).max() < 1e-6  # everything shrinks to zero


def test_missing_candidates_are_rejected(pop):
    E, chosen, user = _flat(pop, slice(0, 5))
    E = E.copy()
    E[0, 3] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        fit_factor_model(E, chosen, user, K, lam=1.0, device="cpu")


def test_fit_linear_recovers_one_user():
    """With one user's weights shared by everyone, ``fit_linear`` on ``z = A e`` finds them back."""
    rng = np.random.default_rng(2)
    Z = rng.standard_normal((5000, 4, K))
    theta = np.array([1.5, -0.5])
    chosen = (rng.random((5000, 1)) > choice_probs(theta, Z).cumsum(axis=1)).sum(axis=1)
    lin = fit_linear(Z, chosen, lam=1e-3, device="cpu", slot_intercepts=True)
    assert lin.info.converged
    np.testing.assert_allclose(lin.theta, theta, atol=0.1)
    np.testing.assert_allclose(lin.b, 0, atol=0.1)
    # Without the option the intercepts are exactly zero: the model of the plan.
    plain = fit_linear(Z, chosen, lam=1e-3, device="cpu")
    assert plain.info.converged and np.array_equal(plain.b, np.zeros(4))
    np.testing.assert_allclose(plain.theta, theta, atol=0.1)


def test_fit_linear_recovers_slot_intercepts():
    """Planted position bias on top of the features is found back, with mean zero."""
    rng = np.random.default_rng(5)
    Z = rng.standard_normal((20000, 4, K))
    theta, b = np.array([1.0, -0.5]), np.array([0.8, 0.1, -0.3, -0.6])
    chosen = (rng.random((20000, 1)) > choice_probs(theta, Z, offset=b).cumsum(axis=1)).sum(axis=1)
    lin = fit_linear(Z, chosen, lam=1e-3, device="cpu", slot_intercepts=True)
    assert lin.info.converged
    np.testing.assert_allclose(lin.theta, theta, atol=0.05)
    np.testing.assert_allclose(lin.b, b, atol=0.05)
    assert abs(lin.b.sum()) < 1e-8


def test_fit_linear_with_no_features_is_the_slot_frequencies():
    """With no features the model is the log of how often each slot is chosen."""
    rng = np.random.default_rng(6)
    freq = np.array([0.4, 0.3, 0.2, 0.1])
    chosen = rng.choice(4, size=20000, p=freq)
    lin = fit_linear(np.zeros((20000, 4, 0)), chosen, lam=1e-3, device="cpu", slot_intercepts=True)
    assert lin.info.converged and lin.theta.shape == (0,)
    observed = np.log(np.bincount(chosen, minlength=4) / len(chosen))
    np.testing.assert_allclose(lin.b, observed - observed.mean(), atol=1e-4)


def test_factor_model_recovers_slot_intercepts():
    """The joint fit finds a position bias shared by every user, and it improves held-out fit."""
    b = np.array([0.7, 0.2, -0.3, -0.6])
    biased = make_population(
        np.random.default_rng(7), n_users=N_USERS, n_questions=N_FIT + 20, K=K, d=16, b=b
    )
    E, chosen, user = _flat(biased, slice(0, N_FIT))
    fit = fit_factor_model(E, chosen, user, K, lam=1.0, device="cpu", slot_intercepts=True)
    assert fit.info.converged
    np.testing.assert_allclose(fit.b, b - b.mean(), atol=0.1)
    # Without the option the intercepts stay at zero.
    plain = fit_factor_model(E, chosen, user, K, lam=1.0, device="cpu")
    assert np.array_equal(plain.b, np.zeros(4))


def _quadratic(target: torch.Tensor):
    x = torch.zeros_like(target, requires_grad=True)
    return x, lambda: 0.5 * (x - target).square().sum()


def test_minimize_stops_at_once_when_already_converged():
    x, f = _quadratic(torch.zeros(3, dtype=torch.float64))
    info = _minimize([x], f, 100, [(1.0, 1e-8)])
    assert info.converged and info.n_iter == 0


def test_minimize_respects_the_iteration_budget():
    target = torch.tensor([[1.0, -2.0], [3.0, 0.5]], dtype=torch.float64)
    x, f = _quadratic(target)
    info = _minimize([x], lambda: f() ** 2, 3, [(1.0, 1e-300)], check_every=2)  # cannot converge
    assert info.n_iter == 3 and not info.converged


def test_minimize_judges_each_row_with_its_weight():
    target = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    x, f = _quadratic(target)
    info = _minimize([x], f, 100, [(torch.tensor([[1.0], [1e12]], dtype=torch.float64), 1e-3)])
    assert info.converged  # the heavy row had to be solved to 1e-15, which a quadratic allows
    np.testing.assert_allclose(x.detach().numpy(), target.numpy(), atol=1e-12)


def test_minimize_gives_up_when_it_stops_making_progress():
    x = torch.ones(2, dtype=torch.float64, requires_grad=True)
    info = _minimize([x], lambda: x.abs().sum(), 100_000, [(1.0, 1e-12)])  # the gradient never vanishes
    assert not info.converged and info.n_iter < 1000
