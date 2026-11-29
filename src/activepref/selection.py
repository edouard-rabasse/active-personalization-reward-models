"""Choosing which comparisons to ask a new user, and replaying their recorded answers.

A strategy is a function ``score(state, rng) -> (n,)`` giving one score per question of the pool;
the replay loop asks the unasked question with the highest score, reveals the recorded answer,
and refits the user's weights. Strategies never see an answer that has not been asked: answers
live in a ``LabelOracle`` that only the loop reads.

    prior = Prior.from_weights(W_train)
    result = run_replay(pool, LabelOracle(chosen), prior, d_optimal, k_max=10)
    curve = top1_accuracy(result.W, Z_test, chosen_test)  # accuracy after 0..k_max questions
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from activepref.adapt import Prior, choice_probs, fisher_info, map_estimate, posterior_precision


@dataclass(frozen=True)
class QuestionSet:
    """A set of comparisons: ``ids`` (n,), features ``Z`` (n, C, K), ``mask`` (n, C) and the fixed
    logit ``offset`` (n, C) of each candidate (the shared slot intercepts; zero when omitted)."""

    ids: np.ndarray
    Z: np.ndarray
    mask: np.ndarray
    offset: np.ndarray | None = None

    def __post_init__(self) -> None:
        mask = np.asarray(self.mask, dtype=bool)
        Z = np.where(mask[..., None], np.asarray(self.Z, dtype=np.float64), 0.0)
        if Z.ndim != 3 or mask.shape != Z.shape[:2] or len(self.ids) != len(Z):
            raise ValueError(f"Inconsistent shapes: ids {len(self.ids)}, Z {Z.shape}, mask {mask.shape}.")
        if not np.isfinite(Z).all():
            raise ValueError("Non-finite features on candidates that the mask says exist.")
        offset = np.zeros(mask.shape) if self.offset is None else self.offset
        offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), mask.shape)
        if not np.isfinite(offset).all():
            raise ValueError("Non-finite offsets.")
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "ids", np.asarray(self.ids))
        object.__setattr__(self, "Z", Z)
        object.__setattr__(self, "mask", mask)

    @classmethod
    def from_embeddings(
        cls,
        ids: np.ndarray,
        E: np.ndarray,
        A: np.ndarray,
        mask: np.ndarray | None = None,
        b: np.ndarray | None = None,
    ) -> QuestionSet:
        """Project embeddings ``E`` (n, C, d) with the shared matrix ``A`` (K, d): ``Z = E A^T``.

        ``b`` (C,) are the shared model's slot intercepts, the same for every comparison.
        """
        E = np.asarray(E)
        mask = np.ones(E.shape[:2], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        E = np.where(mask[..., None], E, 0).astype(np.float64)  # embeddings are stored as float16
        return cls(ids, E @ np.asarray(A, dtype=np.float64).T, mask, b)

    def __len__(self) -> int:
        return len(self.ids)


class LabelOracle:
    """The user's recorded answers, revealed one question at a time."""

    def __init__(self, chosen: np.ndarray) -> None:
        self._chosen = np.asarray(chosen, dtype=np.intp)
        self.asked: list[int] = []

    def reveal(self, index: int) -> int:
        """Answer of question ``index`` (position in the pool); each question can be asked once."""
        if index in self.asked:
            raise ValueError(f"Question {index} was already asked.")
        self.asked.append(index)
        return int(self._chosen[index])


@dataclass(frozen=True)
class ReplayState:
    """What a strategy may look at before choosing the next question."""

    questions: QuestionSet
    prior: Prior
    w_hat: np.ndarray  # (K,) current MAP estimate
    precision: np.ndarray  # (K, K) Laplace posterior precision at w_hat
    asked: np.ndarray  # (n,) bool


Strategy = Callable[[ReplayState, np.random.Generator], np.ndarray]


# --------------------------------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------------------------------


def _entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(axis=-1)


def bald(P: np.ndarray) -> np.ndarray:
    """Mutual information between the answer and whoever is answering, shape ``(n,)``.

    ``P`` has shape ``(S, n, C)``: the choice probabilities of ``S`` "voters" on ``n`` questions.
    Returns ``H(mean_s P) - mean_s H(P_s)``: large when the voters are each confident but disagree,
    zero when they all predict the same thing. The voters are train users for the disagreement
    questionnaire, and posterior samples of one user for the mutual-information strategy.
    """
    return _entropy(P.mean(axis=0)) - _entropy(P).mean(axis=0)


def random(state: ReplayState, rng: np.random.Generator) -> np.ndarray:
    """Uniform choice among the unasked questions."""
    return rng.random(len(state.questions))


def uncertainty(state: ReplayState, rng: np.random.Generator) -> np.ndarray:
    """Entropy of the predicted choice under the current estimate."""
    q = state.questions
    return _entropy(choice_probs(state.w_hat, q.Z, q.mask, q.offset))


def d_optimal(state: ReplayState, rng: np.random.Generator) -> np.ndarray:
    """``log det(Lambda_k + I_q(w_hat))``: how much asking ``q`` shrinks the posterior on ``w``."""
    q = state.questions
    info = fisher_info(state.w_hat, q.Z, q.mask, q.offset)
    return np.linalg.slogdet(state.precision + info)[1]


def mutual_information(n_samples: int = 256) -> Strategy:
    """Expected information gain about ``w``, integrated over the Laplace posterior.

    D-optimal is the approximation of this score that linearizes the model at ``w_hat``; the two
    differ when the posterior is wide enough for the predicted probabilities to vary across it.
    """

    def score(state: ReplayState, rng: np.random.Generator) -> np.ndarray:
        noise = rng.standard_normal((n_samples, len(state.w_hat)))
        chol = np.linalg.cholesky(state.precision)  # precision = L L^T, so cov = L^-T L^-1
        samples = state.w_hat + np.linalg.solve(chol.T, noise.T).T
        q = state.questions
        return bald(choice_probs(samples, q.Z, q.mask, q.offset))

    return score


def disagreement_scores(W_train: np.ndarray, questions: QuestionSet) -> np.ndarray:
    """``D(q)`` for each question: how split the train users are, each voting through the model."""
    return bald(choice_probs(W_train, questions.Z, questions.mask, questions.offset))


def fixed_questionnaire(scores: np.ndarray) -> Strategy:
    """Non-adaptive strategy: ask the questions in decreasing order of ``scores``.

    The scores are computed before the user answers anything, so the order is frozen. Each user is
    asked the top questions of their own pool, since pools differ across users.
    """
    scores = np.array(scores, dtype=np.float64)
    return lambda state, rng: scores


def shadow(primary: Strategy, other: Strategy, log: list[tuple[int, bool, float]], seed: int = 0) -> Strategy:
    """``primary``, while recording at each step what ``other`` would have done in the same state.

    Appends ``(k, same_question, rank_corr)`` to ``log``: the number of questions already asked,
    whether both strategies pick the same next question, and the Spearman correlation of their
    scores over the unasked questions. ``other`` draws from its own generator, so the run is exactly
    the one ``primary`` would have made alone.
    """

    def score(state: ReplayState, rng: np.random.Generator) -> np.ndarray:
        k = int(state.asked.sum())
        a = primary(state, rng)
        b = other(state, np.random.default_rng([seed, k]))
        free = ~state.asked
        same = bool(np.argmax(np.where(free, a, -np.inf)) == np.argmax(np.where(free, b, -np.inf)))
        log.append((k, same, float(spearmanr(a[free], b[free]).statistic)))
        return a

    return score


# --------------------------------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayResult:
    asked: np.ndarray  # (k_max,) positions in the pool, in the order asked
    answers: np.ndarray  # (k_max,) the answers revealed
    W: np.ndarray  # (k_max + 1, K) MAP estimate after 0, 1, ..., k_max questions


def run_replay(
    questions: QuestionSet,
    labels: LabelOracle,
    prior: Prior,
    strategy: Strategy,
    k_max: int = 10,
    rng: np.random.Generator | None = None,
) -> ReplayResult:
    """Ask ``k_max`` questions from the pool one at a time, refitting the weights after each answer."""
    if k_max > len(questions):
        raise ValueError(f"k_max={k_max} exceeds the pool size {len(questions)}.")
    rng = np.random.default_rng() if rng is None else rng
    asked_mask = np.zeros(len(questions), dtype=bool)
    asked: list[int] = []
    answers: list[int] = []
    w_hat = prior.mean.copy()
    precision = prior.precision
    W = [w_hat]
    for _ in range(k_max):
        state = ReplayState(questions, prior, w_hat, precision, asked_mask.copy())
        scores = np.where(asked_mask, -np.inf, strategy(state, rng))
        index = int(np.argmax(scores))  # ties go to the first question of the pool
        answer = labels.reveal(index)
        if not questions.mask[index, answer]:
            raise ValueError(f"Question {questions.ids[index]}: the recorded answer is a missing candidate.")
        asked.append(index)
        answers.append(answer)
        asked_mask[index] = True
        Z, mask, offset = questions.Z[asked], questions.mask[asked], questions.offset[asked]
        w_hat = map_estimate(Z, np.array(answers), prior, mask, offset=offset, w0=w_hat)
        precision = posterior_precision(w_hat, Z, prior, mask, offset)  # all past terms at the new estimate
        W.append(w_hat)
    return ReplayResult(np.array(asked), np.array(answers), np.stack(W))
