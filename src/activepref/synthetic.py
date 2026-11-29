"""Synthetic users drawn from the model itself, to test adaptation where the true weights are known.

The arrays follow the hand-off format of the real pipeline: embeddings ``E`` (L2-normalized), a
shared matrix ``A``, and weight vectors drawn from a known Gaussian population.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from activepref.adapt import Prior, choice_probs
from activepref.experiment import UserData
from activepref.selection import QuestionSet


@dataclass(frozen=True)
class SyntheticPopulation:
    A: np.ndarray  # (K, d)
    population: Prior  # the distribution the users' weights are drawn from
    W: np.ndarray  # (n_users, K) true weights
    E: np.ndarray  # (n_users, n_questions, 4, d)
    chosen: np.ndarray  # (n_users, n_questions)
    b: np.ndarray | None = None  # (n_candidates,) slot intercepts shared by every user, or none

    def questions(self, user: int, rows: slice = slice(None)) -> QuestionSet:
        E = self.E[user, rows]
        return QuestionSet.from_embeddings(np.arange(self.E.shape[1])[rows], E, self.A, b=self.b)

    def user(self, user: int, n_pool: int) -> UserData:
        """The user's first ``n_pool`` questions as their pool, the rest as their test set."""
        pool, test = slice(0, n_pool), slice(n_pool, None)
        return UserData(
            f"user{user}",
            self.questions(user, pool),
            self.chosen[user, pool],
            self.questions(user, test),
            self.chosen[user, test],
        )


def make_population(
    rng: np.random.Generator,
    n_users: int,
    n_questions: int,
    K: int = 4,
    d: int = 32,
    n_candidates: int = 4,
    b: np.ndarray | None = None,
) -> SyntheticPopulation:
    """Draw users, questions and answers. Each user gets their own questions, as in the real data.

    ``b`` (n_candidates,) adds a slot intercept shared by everyone, like the position bias of the
    real data. With ``b=None`` the draws are the same as before it existed.
    """
    A = rng.standard_normal((K, d))  # with unit-norm embeddings, each feature has variance about 1
    root = rng.standard_normal((K, K)) / np.sqrt(K)
    population = Prior(rng.standard_normal(K), root @ root.T + 0.1 * np.eye(K))
    W = rng.multivariate_normal(population.mean, population.cov, size=n_users)
    E = rng.standard_normal((n_users, n_questions, n_candidates, d))
    E /= np.linalg.norm(E, axis=-1, keepdims=True)
    chosen = np.empty((n_users, n_questions), dtype=np.intp)
    for u in range(n_users):
        p = choice_probs(W[u], E[u] @ A.T, offset=b)
        chosen[u] = (rng.random((n_questions, 1)) > p.cumsum(axis=1)).sum(axis=1)
    return SyntheticPopulation(A, population, W, E, chosen, None if b is None else np.asarray(b, float))
