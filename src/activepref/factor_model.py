"""Fitting the shared factor model on the train users (Section 3.2 of the plan).

A candidate with embedding ``e`` in slot ``j`` gets features ``z = A e`` (``A`` of shape ``(K, d)``)
and user ``u`` gives it reward ``b_j + w_u . z``. The user picks one of the ``C`` candidates of a
comparison with probability ``softmax(b_j + w_u . z_j)`` (multinomial logit). ``fit_factor_model``
fits ``A`` and every train ``w_u`` jointly by penalized maximum likelihood, and the slot intercepts
``b`` too when asked to (``slot_intercepts=True``; they are zero otherwise, the model of the plan):

    minimize  sum_i -log p(chosen_i) + lam / 2 * (||A||^2 + ||w_bar||^2 + sum_u ||w_u - w_bar||^2)

The slot intercepts ``b`` (one per position of the candidate in the comparison) capture the position
bias of the annotators, which the embeddings cannot see: an embedding does not depend on where its
response was shown. They are shared by every user, not penalized, and frozen for new users, so a
personalized model and a model that ignores who is answering both start from the same position
bias. Only differences between the ``b_j`` matter; they are returned with mean zero.

A user with few comparisons is shrunk towards the shared mean ``w_bar`` rather than towards zero.
Every parameter is penalized, so the optimum is finite: scaling ``A`` up and all the weights down by
the same factor changes no probability, and the penalty balances the two (the penalty on ``w_bar``
is what keeps the shared direction bounded). Optimizing over ``w_bar`` and that scale, the penalty
is ``lam * ||Q^(1/2) W A||_*`` (nuclear norm), with ``Q = I - 1 1^T / (n_users + 1)``: a nuclear norm
that favors few factors and penalizes what users share less than how they differ.
The problem is not convex; L-BFGS starts from the principal directions of the embeddings and stops
at a local optimum. ``FitInfo.converged`` is False if it ran out of iterations.

``fit_linear`` is the convex single-model case, used for the global model and the baselines. It fits
the same slot intercepts under the same option.

Choice probabilities only depend on differences between the candidates of a comparison, so the
embeddings are centered within each comparison before fitting. The fitted ``A`` still applies to
raw embeddings: ``A e`` and ``A (e - mean)`` give the same probabilities.

The features are stored and multiplied in float32 (they are float16 embeddings to begin with); the
parameters, logits and loss are float64. Fits run on the GPU if one has enough free memory. They are
deterministic on the CPU and reproducible up to rounding on the GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class FitInfo:
    loss: float  # final objective divided by the number of comparisons
    n_iter: int
    grad_ratio: float  # largest gradient norm over its tolerance, at most 1 if converged (see _minimize)
    converged: bool


@dataclass(frozen=True)
class FactorFit:
    """``A`` (K, d), applied to raw embeddings, the train weights ``W`` (n_users, K) and the slot
    intercepts ``b`` (C,), shared by everyone.

    The basis is fixed after fitting: the rows of ``A`` are orthonormal and ordered by how much the
    train users' weights vary along them (the covariance of ``W`` is diagonal, decreasing).
    """

    A: np.ndarray
    W: np.ndarray
    b: np.ndarray
    info: FitInfo


@dataclass(frozen=True)
class LinearFit:
    """One model for everybody: ``theta`` (p,), applied to raw features, and slot intercepts ``b`` (C,)."""

    theta: np.ndarray
    b: np.ndarray
    info: FitInfo


def center(E: np.ndarray) -> np.ndarray:
    """Embeddings minus the mean of their comparison, shape ``(n, C, d)``."""
    return E - E.mean(axis=1, keepdims=True)


def _check(E: np.ndarray, chosen: np.ndarray) -> None:
    if E.ndim != 3 or len(chosen) != len(E):
        raise ValueError(f"Expected E of shape (n, C, d) and n choices, got {E.shape} and {len(chosen)}.")
    if not np.isfinite(E).all():
        raise ValueError("Non-finite embeddings: every comparison must have all its candidates.")


def _features(E: np.ndarray, device: str | None) -> tuple[torch.Tensor, float]:
    """Centered features divided by their RMS norm, as a float32 tensor, and that scale.

    Features of order 1 condition L-BFGS better. A weight ``w`` fitted on the scaled features is
    ``w * scale`` on the centered ones, and penalties are in these scaled units. Without an explicit
    ``device``, the GPU is used only if it has room for a few copies of the features.
    """
    X = np.array(E, dtype=np.float64)  # one copy, then everything in place: E can be large
    X -= X.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.einsum("ncd,ncd->", X, X) / (X.shape[0] * X.shape[1]))
    if X.shape[-1] == 0:
        rms = 1.0  # no features: a model of the slot intercepts alone
    elif rms == 0:
        raise ValueError("All candidates of every comparison are identical.")
    X = (X / rms).astype(np.float32)
    if device is None:
        fits = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 3 * X.nbytes
        device = "cuda" if fits else "cpu"
    return torch.from_numpy(X).to(device), 1 / rms


def _row_norms(g: torch.Tensor) -> torch.Tensor:
    """L2 norm of each vector of a gradient: the whole of a 1-d tensor, each row of a 2-d one."""
    if g.numel() == 0:  # an empty parameter (a model with no features) is always converged
        return g.new_zeros(1)
    return g.reshape(-1, g.shape[-1]).norm(dim=1)


def _minimize(
    params: list[torch.Tensor],
    objective: Callable[[], torch.Tensor],
    max_iter: int,
    blocks: list[tuple[torch.Tensor | float, float]],
    check_every: int = 50,
) -> FitInfo:
    """Full-batch L-BFGS with a strong Wolfe line search on a per-comparison objective.

    ``blocks[i] = (weight, tol)`` sets the stopping rule for ``params[i]``: every vector of its
    gradient (each row of a matrix), times ``weight``, must have an L2 norm below ``tol``. The
    weight puts each block on its own scale instead of the gradient diluted over every comparison:
    for a user's weights it is the number of comparisons divided by that user's comparisons plus
    ``lam``, i.e. the gradient of the user's own objective (their answers and their penalty).
    L-BFGS runs ``check_every`` iterations at a time until the rule holds, ``max_iter`` iterations
    are spent, or a whole chunk fails to lower the loss.
    """
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        tolerance_grad=0.0,  # the rule below decides
        tolerance_change=1e-14,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    def check() -> tuple[float, float]:
        """The loss, and the largest gradient norm relative to its tolerance (at most 1 if converged)."""
        loss = closure().item()
        ratio = max(
            (_row_norms(p.grad * w) / tol).max().item() for p, (w, tol) in zip(params, blocks, strict=True)
        )
        return loss, ratio

    n_iter, (loss, ratio) = 0, check()
    while ratio > 1 and n_iter < max_iter:
        chunk = min(check_every, max_iter - n_iter)
        opt.param_groups[0].update(max_iter=chunk, max_eval=chunk * 5 // 4 + 1)
        opt.step(closure)
        n_iter = opt.state[params[0]]["n_iter"]  # cumulative over the calls to step
        previous, (loss, ratio) = loss, check()
        if not loss < previous:  # L-BFGS made no progress: it is stuck at the noise floor
            break
    return FitInfo(loss, n_iter, ratio, ratio <= 1)


def _principal_directions(X: torch.Tensor, K: int) -> torch.Tensor:
    """The ``K`` leading eigenvectors of ``X^T X`` as rows, shape ``(K, d)``."""
    flat = X.reshape(-1, X.shape[-1])
    _, vecs = torch.linalg.eigh(flat.T @ flat)
    return vecs[:, -K:].flip(1).T.double().contiguous()


def fix_basis(A: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Change of basis that leaves every reward ``W A e`` unchanged.

    Makes the rows of ``A`` orthonormal, then rotates them so that the covariance of the rows of
    ``W`` is diagonal with decreasing variances. Signs are chosen so the mean weight is nonnegative.
    """
    Q, R = np.linalg.qr(A.T)  # A = R^T Q^T, so W A = (W R^T) Q^T
    A, W = Q.T, W @ R.T
    _, rot = np.linalg.eigh(np.atleast_2d(np.cov(W, rowvar=False)))
    rot = rot[:, ::-1]
    rot = rot * np.where(W.mean(axis=0) @ rot < 0, -1.0, 1.0)
    return rot.T @ A, W @ rot


def fit_factor_model(
    E: np.ndarray,
    chosen: np.ndarray,
    user: np.ndarray,
    K: int,
    lam: float,
    *,
    n_users: int | None = None,
    seed: int = 0,
    max_iter: int = 10_000,
    tol: float = 1e-3,
    tol_shared: float = 1e-4,
    device: str | None = None,
    slot_intercepts: bool = False,
) -> FactorFit:
    """Fit ``A`` and the weights of every train user.

    ``E`` (n, C, d): embeddings of each comparison's candidates, all present. ``chosen`` (n,): index
    of the chosen candidate. ``user`` (n,): index in ``0..n_users-1`` of the user who answered.
    ``tol`` is the stopping tolerance of each user's weights and ``tol_shared`` that of ``A`` and
    ``w_bar`` (see ``_minimize``). A user's weights are fitted from few answers, and float32 noise
    in the features limits how small their gradient can get. With ``slot_intercepts``, the intercepts
    ``b`` are fitted too; otherwise they stay at zero and the model is ``softmax(w_u . z_j)``.
    """
    E, chosen, user = np.asarray(E), np.asarray(chosen), np.asarray(user)
    _check(E, chosen)
    n_users = int(user.max()) + 1 if n_users is None else n_users
    if len(user) != len(E) or user.min() < 0 or user.max() >= n_users:
        raise ValueError(f"user must hold one index in 0..{n_users - 1} per comparison.")
    X, scale = _features(E, device)
    dev, n = X.device, len(chosen)
    y = torch.tensor(chosen, dtype=torch.long, device=dev)
    u = torch.tensor(user, dtype=torch.long, device=dev)
    counts = torch.bincount(u, minlength=n_users).double()

    torch.manual_seed(seed)
    A = _principal_directions(X, K).requires_grad_()
    w_bar = torch.zeros(K, dtype=torch.float64, device=dev, requires_grad=True)
    D = (0.01 * torch.randn(n_users, K, dtype=torch.float64, device=dev)).requires_grad_()
    b = torch.zeros(X.shape[1], dtype=torch.float64, device=dev, requires_grad=slot_intercepts)

    def objective() -> torch.Tensor:
        logits = torch.einsum("nck,nk->nc", (X @ A.float().T).double(), w_bar + D[u]) + b
        nll = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        penalty = A.square().sum() + w_bar.square().sum() + D.square().sum()
        return (nll + lam / 2 * penalty) / n

    params, blocks = (
        [A, w_bar, D],
        [(1.0, tol_shared), (1.0, tol_shared), ((n / (counts + lam))[:, None], tol)],
    )
    if slot_intercepts:
        params, blocks = [*params, b], [*blocks, (1.0, tol_shared)]
    info = _minimize(params, objective, max_iter, blocks)
    W = (w_bar + D).detach().cpu().numpy() * scale
    A, W = fix_basis(A.detach().cpu().numpy(), W)
    return FactorFit(A, W, _centered(b), info)


def _centered(b: torch.Tensor) -> np.ndarray:
    """Slot intercepts with mean zero (adding a constant to every logit changes no probability)."""
    b = b.detach().cpu().numpy()
    return b - b.mean()


def fit_linear(
    X: np.ndarray,
    chosen: np.ndarray,
    lam: float,
    *,
    max_iter: int = 10_000,
    tol: float = 1e-4,
    device: str | None = None,
    slot_intercepts: bool = False,
) -> LinearFit:
    """One model for everybody: ``p_j = softmax(b_j + theta . x_j)``, L2 penalty ``lam`` on ``theta``.

    ``X`` (n, C, p) are the candidates' features (``p = 0`` fits the slot intercepts alone). As in
    ``fit_factor_model``, they are centered and scaled to unit RMS for the fit, and ``lam`` is in
    those units; ``theta`` (p,) applies to raw features. ``b`` is not penalized, and stays at zero
    without ``slot_intercepts``.
    """
    X, chosen = np.asarray(X), np.asarray(chosen)
    _check(X, chosen)
    Xt, scale = _features(X, device)
    y = torch.tensor(chosen, dtype=torch.long, device=Xt.device)
    theta = torch.zeros(X.shape[-1], dtype=torch.float64, device=Xt.device, requires_grad=True)
    b = torch.zeros(X.shape[1], dtype=torch.float64, device=Xt.device, requires_grad=slot_intercepts)

    def objective() -> torch.Tensor:
        logits = (Xt @ theta.float()).double() + b
        nll = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        return (nll + lam / 2 * theta.square().sum()) / len(y)

    params = [theta, b] if slot_intercepts else [theta]
    info = _minimize(params, objective, max_iter, [(1.0, tol)] * len(params))
    return LinearFit(theta.detach().cpu().numpy() * scale, _centered(b), info)
