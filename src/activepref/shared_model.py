"""The shared model handed to the selection experiments, chosen on dev users.

    model = load_shared_model()                       # results/shared_model/, tracked in git
    prior = model.prior()                             # empirical-Bayes prior from the train weights
    users = [u.project(model.A, model.b) for u in held_out_users("test")]
    results, per_user = run_experiment(users, prior, model.W)

``uv run fit-shared-model`` refits it. For every ``(K, lam)`` of ``configs/shared_model.toml`` it
fits ``A``, the slot intercepts ``b`` and the train weights on the train users only, then scores the fit on the dev users,
who were never seen by the fit: the prior mean (no adaptation) and the MAP estimate from each dev
user's whole pool, both graded on the user's test comparisons. The pair with the best mean
log-likelihood after adaptation is kept. Baselines that ignore who is answering are scored on the
same comparisons: the response position alone, the response length, and a global model on the
embeddings. Every model, personalized or not, has the same kind of slot intercepts, so the
comparisons between them measure what each adds on top of the position bias. Nothing from test
users enters the fit, the selection or the baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from activepref.adapt import Prior, log_likelihood, map_estimate, top1_accuracy
from activepref.choices import Choices, HeldOutUser, held_out_users, load_choices
from activepref.data import processed_dir
from activepref.embeddings import embeddings_dir
from activepref.factor_model import FactorFit, LinearFit, fit_factor_model, fit_linear
from activepref.splits import Splits, load_splits

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "shared_model.toml"
MODEL_DIR = ROOT / "results" / "shared_model"
CHANCE = 0.25  # the sanity gate: every comparison has four candidates
# Bump when the model's form or file format changes, so models saved by older code are refused.
# 2: slot intercepts b.
MODEL_VERSION = 2


@dataclass(frozen=True)
class ModelConfig:
    seed: int
    K: tuple[int, ...]
    lam: tuple[float, ...]
    global_lam: tuple[float, ...]
    dev_min_per_side: int = 1
    prior_eps: float = 1e-6
    max_iter: int = 10_000
    tol: float = 1e-3
    tol_shared: float = 1e-4


def load_config(path: str | Path = CONFIG_PATH) -> ModelConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return ModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def _inputs(splits: Splits, cfg: ModelConfig) -> dict:
    """What a fit depends on. A saved model is stale if any of these change.

    The split is fingerprinted by its realized assignment (every comparison's group and role), so
    a change to the split code is caught as well as a change to ``configs/splits.toml``.
    """
    c = splits.comparisons
    col = [c[k].astype("string").fillna("") for k in ("comparison_id", "group", "role")]
    rows = col[0] + "," + col[1] + "," + col[2]
    digest = hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()
    return {
        "model_version": MODEL_VERSION,
        "embeddings": f"{processed_dir().name}/{embeddings_dir().name}",
        "split_sha256": digest,
        "config": json.loads(json.dumps(asdict(cfg))),  # as it reads back from meta.json
    }


# --------------------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedModel:
    """``A`` (K, d) maps raw embeddings to features; ``W`` (n_train, K) holds the train weights;
    ``b`` (C,) are the slot intercepts, shared by everyone and frozen for new users.

    The rows of ``W`` are sorted by their own values (``unlink``) and no annotator ID is stored: the
    published model describes the population of train users, not who is who. (Anyone refitting
    the same model locally can still match rows by value.) ``Selection.fit.W`` holds the
    rows in the order of ``Choices.users()`` for anyone refitting locally.
    """

    A: np.ndarray
    W: np.ndarray
    b: np.ndarray
    prior_eps: float

    @property
    def K(self) -> int:
        return self.A.shape[0]

    def prior(self) -> Prior:
        return Prior.from_weights(self.W, self.prior_eps)

    def save(self, out_dir: Path, inputs: dict, meta: dict, table: pd.DataFrame | None = None) -> None:
        """Write ``model.npz``, ``meta.json`` and ``selection.csv`` together.

        Everything goes to a temporary folder that then replaces ``out_dir``, so an interrupted save
        never leaves files from two different fits side by side. The previous model is kept in
        ``<out_dir>.old`` during the swap; ``load_shared_model`` falls back to it if the swap was cut.
        This protects against an interrupted save, not against loading while another process saves.
        """
        tmp, old = _sibling(out_dir, ".tmp"), _sibling(out_dir, ".old")
        if not out_dir.exists() and old.exists():  # an earlier swap was interrupted
            old.rename(out_dir)
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        np.savez(tmp / "model.npz", A=self.A, W=self.W, b=self.b)
        meta = {**meta, "K": self.K, "prior_eps": self.prior_eps, **inputs}
        (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if table is not None:
            table.to_csv(tmp / "selection.csv", index=False, float_format="%.6g")
        shutil.rmtree(old, ignore_errors=True)
        if out_dir.exists():
            out_dir.rename(old)
        tmp.rename(out_dir)
        shutil.rmtree(old, ignore_errors=True)


def unlink(W: np.ndarray) -> np.ndarray:
    """The rows of ``W`` in an order that depends only on their values (lexicographic, first column
    first). Unlike a seeded shuffle, it cannot be undone from the public seed and split code."""
    return W[np.lexsort(W.T[::-1])]


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def load_shared_model(path: str | Path = MODEL_DIR, *, check: bool = True) -> SharedModel:
    """The saved model.

    With ``check`` (the default), raises if it was fitted on other embeddings, another split or
    another ``configs/shared_model.toml``; this rebuilds the split, which takes a few seconds.
    """
    path = Path(path)
    if not path.exists() and _sibling(path, ".old").exists():  # a save was interrupted mid-swap
        path = _sibling(path, ".old")
    meta = json.loads((path / "meta.json").read_text())
    if check:
        for key, current in _inputs(load_splits(), load_config()).items():
            if meta.get(key) != current:
                raise ValueError(
                    f"{path} was fitted with another {key} than the current one. "
                    "Refit with `uv run fit-shared-model`."
                )
    with np.load(path / "model.npz") as f:
        if "b" not in f:
            raise ValueError(
                f"{path} has no slot intercepts: it predates them. Refit with `uv run fit-shared-model`."
            )
        model = SharedModel(f["A"], f["W"], f["b"], meta["prior_eps"])
    finite = np.isfinite(model.A).all() and np.isfinite(model.W).all() and np.isfinite(model.b).all()
    if model.K != meta["K"] or model.W.shape[1] != model.K or not finite:
        raise ValueError(f"{path} is corrupt: A {model.A.shape}, W {model.W.shape}, K = {meta['K']}.")
    return model


# --------------------------------------------------------------------------------------------------
# Scoring on dev users
# --------------------------------------------------------------------------------------------------

Featurizer = Callable[[Choices], np.ndarray]

# Each baseline also has slot intercepts (see fit_linear), so "position" needs no features at all.
BASELINES: dict[str, Featurizer] = {
    "position": lambda c: np.zeros((len(c), c.E.shape[1], 0)),
    "length": lambda c: np.log(c.n_tokens)[..., None],
    "global": lambda c: c.E,
}


def _score(w: np.ndarray, Z: np.ndarray, chosen: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean log-likelihood and top-1 accuracy of one user's test answers, with slot intercepts ``b``."""
    ll = log_likelihood(w, Z, chosen, offset=b) / len(chosen)
    return ll, float(top1_accuracy(w, Z, chosen, offset=b))


def score_factor(fit: FactorFit, users: list[HeldOutUser], prior_eps: float) -> pd.DataFrame:
    """Per dev user: test log-likelihood and accuracy with no adaptation and after MAP on the pool."""
    prior = Prior.from_weights(fit.W, prior_eps)
    rows = []
    for u in users:
        Z_pool, Z_test = u.pool.E @ fit.A.T, u.test.E @ fit.A.T
        w = map_estimate(Z_pool, u.pool.chosen, prior, offset=fit.b)
        k0, pool = _score(prior.mean, Z_test, u.test.chosen, fit.b), _score(w, Z_test, u.test.chosen, fit.b)
        rows.append((*k0, *pool))
    return pd.DataFrame(rows, columns=["ll_k0", "acc_k0", "ll_pool", "acc_pool"])


def score_linear(fit: LinearFit, featurize: Featurizer, users: list[HeldOutUser]) -> pd.DataFrame:
    """Per dev user: test log-likelihood and accuracy of one model shared by everybody."""
    rows = [_score(fit.theta, featurize(u.test), u.test.chosen, fit.b) for u in users]
    return pd.DataFrame(rows, columns=["ll_k0", "acc_k0"])


def summarize(per_user: pd.DataFrame) -> dict[str, float]:
    """Mean over users of each column, and its standard error (``<column>_se``)."""
    out = {}
    for col in per_user:
        out[col] = per_user[col].mean()
        out[f"{col}_se"] = per_user[col].std(ddof=1) / np.sqrt(len(per_user))
    return out


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Selection:
    model: SharedModel
    lam: float
    fit: FactorFit
    table: pd.DataFrame  # one row per fitted model, factor models and baselines


def select(
    train: Choices,
    dev_users: list[HeldOutUser],
    cfg: ModelConfig,
    *,
    device: str | None = None,
    log: Callable[[str], None] = print,
) -> Selection:
    """Fit every ``(K, lam)`` on ``train``, score it on ``dev_users`` and keep the best."""
    ids, user = train.users()
    opts = {"max_iter": cfg.max_iter, "device": device}
    rows, best = [], None
    for K in cfg.K:
        for lam in cfg.lam:
            fit = fit_factor_model(
                train.E,
                train.chosen,
                user,
                K,
                lam,
                n_users=len(ids),
                seed=cfg.seed,
                tol=cfg.tol,
                tol_shared=cfg.tol_shared,
                **opts,
            )
            stats = summarize(score_factor(fit, dev_users, cfg.prior_eps))
            rows.append({"model": "factor", "K": K, "lam": lam, **stats, **_fit_columns(fit.info)})
            log(f"factor K={K:<2} lam={lam:<6g} {_line(stats)}  ({_status(fit.info)})")
            if not fit.info.converged:
                continue  # never hand over a fit that did not reach an optimum
            if best is None or stats["ll_pool"] > best[0]:  # ties keep the smaller K and lam
                best = (stats["ll_pool"], K, lam, fit)
    for name, featurize in BASELINES.items():
        for lam in cfg.global_lam if name == "global" else (1e-3,):
            lin = fit_linear(featurize(train), train.chosen, lam, tol=cfg.tol_shared, **opts)
            stats = summarize(score_linear(lin, featurize, dev_users))
            rows.append({"model": name, "lam": lam, **stats, **_fit_columns(lin.info)})
            log(f"{name:<8} lam={lam:<6g} {_line(stats)}  ({_status(lin.info)})")
    if best is None:
        raise RuntimeError("No factor model converged; raise max_iter or check the data.")
    _, K, lam, fit = best
    _warn_on_edge(cfg, lam, log)
    model = SharedModel(fit.A, unlink(fit.W), fit.b, cfg.prior_eps)
    return Selection(model, lam, fit, pd.DataFrame(rows))


def _status(info) -> str:
    return f"{info.n_iter} iterations" + ("" if info.converged else ", NOT CONVERGED")


def _fit_columns(info) -> dict:
    return {"converged": info.converged, "n_iter": info.n_iter, "train_loss": info.loss}


def _line(stats: dict[str, float]) -> str:
    parts = [f"k=0: ll {stats['ll_k0']:.4f} acc {stats['acc_k0']:.3f}"]
    if "ll_pool" in stats:
        parts.append(f"pool: ll {stats['ll_pool']:.4f} acc {stats['acc_pool']:.3f}")
    return " | ".join(parts)


def _warn_on_edge(cfg: ModelConfig, lam: float, log: Callable[[str], None]) -> None:
    if len(cfg.lam) > 1 and lam in (min(cfg.lam), max(cfg.lam)):
        log(f"Warning: the chosen lam = {lam:g} is on the edge of the grid; consider widening it.")


def check_sanity_gate(table: pd.DataFrame, K: int, lam: float) -> None:
    """The plan's gate: the chosen shared model must beat chance on held-out comparisons."""
    row = table[(table["model"] == "factor") & (table["K"] == K) & (table["lam"] == lam)].iloc[0]
    if not min(row["acc_k0"], row["acc_pool"]) > CHANCE:
        raise RuntimeError(f"Sanity gate failed: dev accuracy {row['acc_k0']:.3f} / {row['acc_pool']:.3f}.")


def fit_and_save(
    out_dir: Path = MODEL_DIR, cfg: ModelConfig | None = None, device: str | None = None
) -> Selection:
    cfg = cfg or load_config()
    splits = load_splits()
    train = load_choices("train", splits=splits)
    dev_users = held_out_users("dev", min_per_side=cfg.dev_min_per_side, splits=splits)
    print(
        f"{len(train)} train comparisons from {len(set(train.annotator_id))} users; {len(dev_users)} dev users"
    )
    sel = select(train, dev_users, cfg, device=device)
    check_sanity_gate(sel.table, sel.model.K, sel.lam)
    meta = {
        "lam": sel.lam,
        "fit": asdict(sel.fit.info),
        "n_train_comparisons": len(train),
        "n_dev_users": len(dev_users),
        "b": sel.model.b.tolist(),
    }
    sel.model.save(out_dir, _inputs(splits, cfg), meta, sel.table)
    print(f"Chose K = {sel.model.K}, lam = {sel.lam:g}, slot intercepts b = {np.round(sel.model.b, 3)}.")
    print(f"Saved to {out_dir}.")
    return sel


def main() -> None:
    """``uv run fit-shared-model``: choose K and lam on dev, save the model to results/shared_model/."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()
    fit_and_save(args.out, device=args.device)


if __name__ == "__main__":
    main()
