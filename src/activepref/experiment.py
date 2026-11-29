"""Run every selection strategy on every new user and collect the accuracy curves.

    results, users = run_experiment(test_users, prior, W_train)

``results`` has one row per (user, strategy, seed, k): the accuracy and the log-likelihood on the
user's test comparisons after ``k`` questions. ``users`` has one row per user with the two reference
points, no adaptation and the oracle, on both metrics. ``activepref.stats`` turns ``results`` into the tests.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from activepref.adapt import Prior, log_likelihood, map_estimate, top1_accuracy
from activepref.selection import (
    LabelOracle,
    QuestionSet,
    Strategy,
    d_optimal,
    disagreement_scores,
    fixed_questionnaire,
    mutual_information,
    random,
    run_replay,
    shadow,
    uncertainty,
)

# Strategies whose choices depend on random draws; only `random` is averaged over several seeds.
RANDOM = "random"
USER_COLUMNS = [
    "user_id",
    "n_pool",
    "n_test",
    "no_adaptation",
    "oracle",
    "no_adaptation_log_lik",
    "oracle_log_lik",
]


@dataclass(frozen=True)
class UserData:
    """One new user: the pool their questions are drawn from and their held-out test comparisons."""

    user_id: str
    pool: QuestionSet
    pool_chosen: np.ndarray
    test: QuestionSet
    test_chosen: np.ndarray


def flip_labels(chosen: np.ndarray, mask: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Corrupt a share ``rate`` of the answers (R1).

    ``round(rate * n)`` answers, drawn without replacement, are each replaced by one of the other
    existing candidates of that comparison, uniformly at random.
    """
    chosen = np.array(chosen, dtype=np.intp)
    for i in rng.choice(len(chosen), size=round(rate * len(chosen)), replace=False):
        others = np.flatnonzero(mask[i] & (np.arange(mask.shape[1]) != chosen[i]))
        chosen[i] = rng.choice(others)
    return chosen


def mean_log_lik(W: np.ndarray, questions: QuestionSet, chosen: np.ndarray) -> np.ndarray:
    """Log-probability of the user's choices, per comparison, for each weight vector of ``W`` (T, K).

    Accuracy only counts whether the top candidate is the chosen one; this also credits putting more
    probability on it. Guessing uniformly among four candidates gives ``log(1/4) = -1.386``.
    """
    W = np.atleast_2d(W)
    args = (questions.Z, chosen, questions.mask, questions.offset)
    return np.array([log_likelihood(w, *args) for w in W]) / len(questions)


def _rng(seed: int, user_id: str, *stream: int) -> np.random.Generator:
    """A generator that depends on the user and not on which other users are in the run."""
    return np.random.default_rng([seed, zlib.crc32(str(user_id).encode()), *stream])


def user_strategies(pool: QuestionSet, W_train: np.ndarray, mi_samples: int = 256) -> dict[str, Strategy]:
    """The five strategies of Section 3.3. The disagreement ranking is frozen here, before any answer."""
    return {
        RANDOM: random,
        "uncertainty": uncertainty,
        "d_optimal": d_optimal,
        "mutual_information": mutual_information(mi_samples),
        "disagreement": fixed_questionnaire(disagreement_scores(W_train, pool)),
    }


def run_experiment(
    users: Iterable[UserData],
    prior: Prior,
    W_train: np.ndarray,
    *,
    k_max: int = 10,
    n_random_seeds: int = 5,
    label_noise: float = 0.0,
    seed: int = 0,
    mi_samples: int = 256,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay every strategy on every user.

    ``label_noise`` corrupts that share of each user's *pool* answers (see ``flip_labels``); test
    answers are never touched. The oracle then also learns from the corrupted pool, since it is the
    best any strategy could do with the answers available.
    """
    rows, user_rows = [], []
    for user in users:
        pool_chosen = np.asarray(user.pool_chosen)
        if label_noise:
            pool_chosen = flip_labels(pool_chosen, user.pool.mask, label_noise, _rng(seed, user.user_id, 0))
        for name, strategy in user_strategies(user.pool, W_train, mi_samples).items():
            for s in range(n_random_seeds if name == RANDOM else 1):
                rng = _rng(seed, user.user_id, 1, s)
                replay = run_replay(user.pool, LabelOracle(pool_chosen), prior, strategy, k_max, rng)
                accuracy = top1_accuracy(
                    replay.W, user.test.Z, user.test_chosen, user.test.mask, user.test.offset
                )
                log_lik = mean_log_lik(replay.W, user.test, user.test_chosen)
                asked = [None, *user.pool.ids[replay.asked].tolist()]
                rows += [
                    (user.user_id, name, s, k, accuracy[k], log_lik[k], asked[k]) for k in range(k_max + 1)
                ]
        w_oracle = map_estimate(user.pool.Z, pool_chosen, prior, user.pool.mask, offset=user.pool.offset)
        test = (user.test.Z, user.test_chosen, user.test.mask, user.test.offset)
        user_rows.append(
            (
                user.user_id,
                len(user.pool),
                len(user.test),
                float(top1_accuracy(prior.mean, *test)),
                float(top1_accuracy(w_oracle, *test)),
                float(mean_log_lik(prior.mean, user.test, user.test_chosen)[0]),
                float(mean_log_lik(w_oracle, user.test, user.test_chosen)[0]),
            )
        )
    results = pd.DataFrame(rows, columns=["user_id", "strategy", "seed", "k", "accuracy", "log_lik", "asked"])
    return results, pd.DataFrame(user_rows, columns=USER_COLUMNS)


def selector_agreement(
    users: Iterable[UserData], prior: Prior, *, k_max: int = 10, seed: int = 0, mi_samples: int = 256
) -> pd.DataFrame:
    """Where mutual information departs from D-optimal: one row per (user, k).

    Along each user's D-optimal run, before question ``k + 1``: ``same_question`` says whether
    mutual information would ask the same one, ``rank_corr`` is the Spearman correlation of the two
    scores over the unasked questions.
    """
    rows = []
    for user in users:
        log: list[tuple[int, bool, float]] = []
        strategy = shadow(
            d_optimal, mutual_information(mi_samples), log, zlib.crc32(str(user.user_id).encode())
        )
        run_replay(
            user.pool, LabelOracle(user.pool_chosen), prior, strategy, k_max, _rng(seed, user.user_id, 1, 0)
        )
        rows += [(user.user_id, *entry) for entry in log]
    return pd.DataFrame(rows, columns=["user_id", "k", "same_question", "rank_corr"])
