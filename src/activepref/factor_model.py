"""Fitting the shared factor model on the train users (Section 3.2 of the plan).

A candidate with embedding ``e`` gets features ``z = A e`` (``A`` of shape ``(K, d)``) and user ``u``
gives it reward ``w_u . z``. The user picks one of the ``C`` candidates of a comparison with
probability ``softmax(w_u . z_j)`` (multinomial logit). ``fit_factor_model`` fits ``A`` and every
train ``w_u`` jointly by penalized maximum likelihood:

    minimize  sum_i -log p(chosen_i) + lam / 2 * sum_u ||w_u - w_bar||^2,  with A A^T = I

``w_bar`` is a free shared mean, so a user with few comparisons is shrunk towards the average user
rather than towards zero. Only the span of ``A``'s rows matters: any invertible change of basis of
``z``, compensated in every ``w_u``, gives the same probabilities. Orthonormal rows remove the scale
part of that freedom, so the penalty on the weights means something; ``A`` is parametrized as
``L^-1 B`` with ``L L^T = B B^T`` (Gram-Schmidt on the rows of a free matrix ``B``).
The problem is not convex; L-BFGS starts from the principal directions of the embeddings and stops
at a local optimum. ``FitInfo.converged`` is False if it ran out of iterations, which is also what
happens if the pooled choices are separable and ``w_bar`` diverges; if a trial step made ``B``
singular, the Cholesky factorization raises instead of returning a wrong fit.

``fit_linear`` is the convex single-model case, used for the global model and the baselines.

Choice probabilities only depend on differences between the candidates of a comparison, so the
embeddings are centered within each comparison before fitting. The fitted ``A`` still applies to
raw embeddings: ``A e`` and ``A (e - mean)`` give the same probabilities.

Fits run in float64, on the GPU if one has enough free memory. They are deterministic on the CPU and
reproducible up to rounding on the GPU.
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
    grad_norm: float  # largest gradient entry, each block on its own scale (see _minimize)
    converged: bool


@dataclass(frozen=True)
class FactorFit:
    """``A`` (K, d), applied to raw embeddings, and the train weights ``W`` (n_users, K).

    The basis is fixed after fitting: the rows of ``A`` are orthonormal and ordered by how much the
    train users' weights vary along them (the covariance of ``W`` is diagonal, decreasing).
    """

    A: np.ndarray
    W: np.ndarray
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
    """Centered features divided by their RMS norm, as a float64 tensor, and that scale.

    Features of order 1 condition L-BFGS better. A weight ``w`` fitted on the scaled features is
    ``w * scale`` on the centered ones, and penalties are in these scaled units. Without an explicit
    ``device``, the GPU is used only if it has room for a few copies of the features.
    """
    X = np.array(E, dtype=np.float64)  # one copy, then everything in place: E can be large
    X -= X.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.einsum("ncd,ncd->", X, X) / (X.shape[0] * X.shape[1]))
    if rms == 0:
        raise ValueError("All candidates of every comparison are identical.")
    X /= rms
    if device is None:
        fits = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 3 * X.nbytes
        device = "cuda" if fits else "cpu"
    return torch.from_numpy(X).to(device), 1 / rms


def _minimize(
    params: list[torch.Tensor],
    objective: Callable[[], torch.Tensor],
    max_iter: int,
    tol: float,
    weights: list[torch.Tensor | float],
) -> FitInfo:
    """Full-batch L-BFGS with a strong Wolfe line search on a per-comparison objective.

    ``weights[i]`` scales the gradient of ``params[i]`` for the stopping rule, so that each block
    is judged on its own scale instead of the gradient diluted over every comparison. For a user's
    weights it is the number of comparisons divided by that user's comparisons plus ``lam``: the
    gradient of the user's own objective (their answers and their penalty), per unit of curvature.
    """
    biggest = max(float(torch.as_tensor(w).max()) for w in weights)
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=max_iter,
        max_eval=2 * max_iter,
        tolerance_grad=tol / biggest,  # implies the weighted rule below
        tolerance_change=1e-14,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    opt.step(closure)
    loss = closure()
    grad = max((p.grad * w).abs().max().item() for p, w in zip(params, weights, strict=True))
    return FitInfo(loss.item(), opt.state[params[0]]["n_iter"], grad, grad <= tol)


def _principal_directions(X: torch.Tensor, K: int) -> torch.Tensor:
    """The ``K`` leading eigenvectors of ``X^T X`` as rows, shape ``(K, d)``."""
    flat = X.reshape(-1, X.shape[-1])
    _, vecs = torch.linalg.eigh(flat.T @ flat)
    return vecs[:, -K:].flip(1).T.contiguous()


def _orthonormal_rows(B: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt on the rows of ``B``: ``L^-1 B`` with ``L L^T = B B^T``. Smooth in ``B``."""
    L = torch.linalg.cholesky(B @ B.T)
    return torch.linalg.solve_triangular(L, B, upper=False)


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
    tol: float = 1e-5,
    device: str | None = None,
) -> FactorFit:
    """Fit ``A`` and the weights of every train user.

    ``E`` (n, C, d): embeddings of each comparison's candidates, all present. ``chosen`` (n,): index
    of the chosen candidate. ``user`` (n,): index in ``0..n_users-1`` of the user who answered.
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
    B = _principal_directions(X, K).requires_grad_()
    w_bar = torch.zeros(K, dtype=torch.float64, device=dev, requires_grad=True)
    D = (0.01 * torch.randn(n_users, K, dtype=torch.float64, device=dev)).requires_grad_()

    def objective() -> torch.Tensor:
        logits = torch.einsum("nck,nk->nc", X @ _orthonormal_rows(B).T, w_bar + D[u])
        nll = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        return (nll + lam / 2 * D.square().sum()) / n

    info = _minimize([B, w_bar, D], objective, max_iter, tol, [1.0, 1.0, (n / (counts + lam))[:, None]])
    A = _orthonormal_rows(B).detach().cpu().numpy()
    W = (w_bar + D).detach().cpu().numpy() * scale
    A, W = fix_basis(A, W)
    return FactorFit(A, W, info)


def fit_linear(
    X: np.ndarray,
    chosen: np.ndarray,
    lam: float,
    *,
    max_iter: int = 10_000,
    tol: float = 1e-5,
    device: str | None = None,
) -> tuple[np.ndarray, FitInfo]:
    """One weight vector ``theta`` for everybody: ``p_j = softmax(theta . x_j)``, L2 penalty ``lam``.

    ``X`` (n, C, p) are the candidates' features. As in ``fit_factor_model``, they are centered and
    scaled to unit RMS for the fit, and ``lam`` is in those units; ``theta`` (p,) applies to raw
    features. Returns ``theta`` and the fit summary.
    """
    X, chosen = np.asarray(X), np.asarray(chosen)
    _check(X, chosen)
    Xt, scale = _features(X, device)
    y = torch.tensor(chosen, dtype=torch.long, device=Xt.device)
    theta = torch.zeros(X.shape[-1], dtype=torch.float64, device=Xt.device, requires_grad=True)

    def objective() -> torch.Tensor:
        nll = torch.nn.functional.cross_entropy(Xt @ theta, y, reduction="sum")
        return (nll + lam / 2 * theta.square().sum()) / len(y)

    info = _minimize([theta], objective, max_iter, tol, [1.0])
    return theta.detach().cpu().numpy() * scale, info
