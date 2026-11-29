"""Adapting the reward model to one new user (Section 3.3 of the plan).

The shared model is frozen. A comparison is described by the features of its candidates,
``Z`` of shape ``(n, C, K)`` (``C = 4``, ``z = A e``), and the user by a weight vector ``w`` of size
``K``. The user picks candidate ``j`` with probability ``softmax_j(w . z_j)``.

``mask`` of shape ``(n, C)`` marks the candidates that exist; a missing candidate gets probability
zero. Every function accepts ``mask=None`` when all candidates exist.

``offset`` adds a fixed term to every logit, shape ``(C,)`` or ``(n, C)``. The shared model uses it
for the slot intercepts ``b_j``, fitted on train users and the same for everybody: the reward of
candidate ``j`` is ``b_j + w . z_j``. It is not estimated for a new user, so it does not enter the
Fisher information except through the probabilities. ``offset=None`` means no offset.

All of this is invariant to the choice of basis of the shared model: replacing ``z`` by ``M z`` and
every ``w`` by ``M^-T w`` changes no probability, no selected question and no accuracy, provided
the features, the train weights and the prior all come from the same fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np


def _zero_missing(Z: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Features with missing candidates set to zero (they may be NaN in storage)."""
    Z = np.asarray(Z, dtype=np.float64)
    return Z if mask is None else np.where(np.asarray(mask)[..., None], Z, 0.0)


def _logits(
    w: np.ndarray, Z: np.ndarray, mask: np.ndarray | None, offset: np.ndarray | None = None
) -> np.ndarray:
    logits = np.einsum("...k,nck->...nc", np.asarray(w, dtype=np.float64), _zero_missing(Z, mask))
    if offset is not None:
        logits = logits + np.asarray(offset, dtype=np.float64)
    return logits if mask is None else np.where(mask, logits, -np.inf)


def choice_probs(
    w: np.ndarray, Z: np.ndarray, mask: np.ndarray | None = None, offset: np.ndarray | None = None
) -> np.ndarray:
    """Probability of each candidate, shape ``(n, C)``.

    ``w`` may also be a stack of weight vectors ``(S, K)``, giving shape ``(S, n, C)``.
    """
    logits = _logits(w, Z, mask, offset)
    logits = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=-1, keepdims=True)


def log_likelihood(
    w: np.ndarray,
    Z: np.ndarray,
    chosen: np.ndarray,
    mask: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> float:
    """Log-probability of the observed choices under weights ``w``."""
    logits = _logits(w, Z, mask, offset)
    top = logits.max(axis=-1, keepdims=True)
    log_norm = top[:, 0] + np.log(np.exp(logits - top).sum(axis=-1))
    return float((logits[np.arange(len(chosen)), chosen] - log_norm).sum())


def fisher_info(
    w: np.ndarray, Z: np.ndarray, mask: np.ndarray | None = None, offset: np.ndarray | None = None
) -> np.ndarray:
    """Fisher information of each comparison about ``w``, shape ``(n, K, K)``.

    ``I_q(w) = sum_j p_j (z_j - zbar)(z_j - zbar)^T`` with ``zbar = sum_j p_j z_j``. For this model
    it is also minus the Hessian of the log-likelihood, whatever the answer, so it can be computed
    for a question before the user answers it.
    """
    p = choice_probs(w, Z, mask, offset)
    centered = _zero_missing(Z, mask)
    centered = centered - np.einsum("nc,nck->nk", p, centered)[:, None, :]
    return np.einsum("nc,nck,ncl->nkl", p, centered, centered)


@dataclass(frozen=True)
class Prior:
    """Gaussian prior ``N(mean, cov)`` on a new user's weights."""

    mean: np.ndarray  # (K,)
    cov: np.ndarray  # (K, K)

    @classmethod
    def from_weights(cls, W_train: np.ndarray, eps: float = 1e-6) -> Prior:
        """Empirical-Bayes prior: mean and covariance of the train users' weights.

        ``eps`` times the average variance is added to the diagonal so the covariance is invertible
        even when the train weights do not span every direction.
        """
        W_train = np.asarray(W_train, dtype=np.float64)
        K = W_train.shape[1]
        cov = np.atleast_2d(np.cov(W_train, rowvar=False))
        return cls(W_train.mean(axis=0), cov + eps * np.trace(cov) / K * np.eye(K))

    @cached_property
    def precision(self) -> np.ndarray:
        return np.linalg.inv(self.cov)


def posterior_precision(
    w: np.ndarray,
    Z: np.ndarray,
    prior: Prior,
    mask: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Laplace posterior precision ``prior.precision + sum_i I_{q_i}(w)`` over the asked questions."""
    return prior.precision + fisher_info(w, Z, mask, offset).sum(axis=0)


def map_estimate(
    Z: np.ndarray,
    chosen: np.ndarray,
    prior: Prior,
    mask: np.ndarray | None = None,
    *,
    offset: np.ndarray | None = None,
    w0: np.ndarray | None = None,
    tol: float = 1e-16,
    max_iter: int = 100,
) -> np.ndarray:
    """MAP estimate of the user's weights from their answers to the comparisons ``Z``.

    Newton's method with backtracking on the negative log-posterior, which is strictly convex, so
    it converges to the unique optimum from any start. With no answers it returns the prior mean.
    """
    chosen = np.asarray(chosen, dtype=np.intp)
    if len(chosen) == 0:
        return prior.mean.copy()
    Z = _zero_missing(Z, mask)
    P = prior.precision
    z_chosen = Z[np.arange(len(chosen)), chosen]

    def objective(w: np.ndarray) -> float:
        d = w - prior.mean
        return -log_likelihood(w, Z, chosen, mask, offset) + 0.5 * d @ P @ d

    w = (prior.mean if w0 is None else np.asarray(w0, dtype=np.float64)).copy()
    for _ in range(max_iter):
        p = choice_probs(w, Z, mask, offset)
        grad = -(z_chosen - np.einsum("nc,nck->nk", p, Z)).sum(axis=0) + P @ (w - prior.mean)
        step = np.linalg.solve(posterior_precision(w, Z, prior, mask, offset), grad)
        decrement = grad @ step  # twice the decrease predicted by the quadratic model
        if decrement < tol:
            return w
        f, t = objective(w), 1.0
        # Near the optimum the full Newton step is safe, and the decrease is too small to measure.
        while decrement > 1e-8 and objective(w - t * step) > f - 0.25 * t * decrement and t > 1e-10:
            t /= 2
        w = w - t * step
    raise RuntimeError(f"MAP estimation did not converge in {max_iter} Newton steps.")


def top1_accuracy(
    w: np.ndarray,
    Z: np.ndarray,
    chosen: np.ndarray,
    mask: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Share of comparisons where the highest-reward candidate is the one the user chose.

    ``w`` may be a stack ``(T, K)``, for example the estimates after each question, giving ``(T,)``.
    """
    return (_logits(w, Z, mask, offset).argmax(axis=-1) == np.asarray(chosen)).mean(axis=-1)
