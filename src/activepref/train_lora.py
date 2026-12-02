"""Train the LoRA reward model on the shared model's objective, on train users only.

    uv run encode-lora --encoder qwen    # frozen-Qwen features, for the warm start (and the control)
    uv run train-lora                    # writes <lora root>/<tag>/ (see activepref.lora)

The model is Qwen2.5-0.5B-Instruct with a LoRA adapter (``configs/lora.toml``); a candidate's
features are its hidden state ``h`` at the closing token (``activepref.lora``). On top sits the
shared model's head, the same objective as ``factor_model.fit_factor_model``:

    logit_j = b_j + (w_bar + D_u) . (A x_j),   x_j = (h_j - mean of the comparison's h) / rms
    loss    = mean over the batch of [-log p(chosen) + lam / 2 * ||D_u||^2 / n_u]
              + lam / 2 * (||A||^2 + ||w_bar||^2) / n_train

where ``n_u`` is user ``u``'s number of train comparisons, so that one epoch of this minibatch loss
is the full-batch objective of the factor model divided by ``n_train``. ``rms`` is fixed at the
start (the RMS norm of the centered frozen features, as in ``factor_model._features``).

1. **Warm start.** The head starts at the fit of the factor model on the frozen-Qwen features of
   the train comparisons (the ``qwen`` cache): the LoRA, initialized at zero, starts from the shared
   model's optimum on the base features and the per-user offsets ``D`` are already fitted.
2. **Training.** One pass over the train comparisons in a seeded random order (batches grouped by
   length to save padding), AdamW for the adapter and ``A, w_bar, b``, SparseAdam for ``D`` (a
   user's row moves only when the user is in the batch), cosine schedule with warmup, bf16 autocast,
   gradient checkpointing.
3. **Early stopping on dev users only.** Every ``eval_every`` steps (and at step 0), the features of
   a fixed subset of eligible dev users are recomputed; with the current ``A``, ``b`` and the
   empirical-Bayes prior of the current train weights, each user's MAP estimate on their pool is
   scored on their test side: the criterion of ``fit-shared-model``. The best adapter is kept, and
   training stops after ``patience`` evals without improvement. No test user is ever loaded.

4. **Checkpoints.** At every eval, and when the time budget (``--time-budget``, for jobs with a time
   limit) runs out, the whole training state (adapter, head, optimizers, schedules, RNG, dev curve)
   goes to ``<out>.ckpt/``; the next ``train-lora`` with the same config and split resumes from it on
   the same batches. The checkpoint is deleted once the run is finished.

The head is thrown away after training: ``fit-shared-model --variant lora`` refits ``A``, the
weights and the prior on the frozen LoRA features. Seeds are fixed in code; the GPU makes the run
reproducible up to rounding.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from activepref import lora
from activepref.adapt import Prior, log_likelihood, map_estimate, top1_accuracy
from activepref.data import PROCESSING_VERSION, RESPONSE_COLS, REVISION, load_comparisons
from activepref.factor_model import fit_factor_model
from activepref.shared_model import split_sha256
from activepref.splits import Splits, load_splits
from activepref.splits import load_config as load_split_config

C = len(RESPONSE_COLS)
EXIT_UNFINISHED = 75  # exit code of a run stopped by its time budget (EX_TEMPFAIL): run it again


# --------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tokens:
    """The truncated token IDs of the ``C`` candidates of ``n`` comparisons, stored flat."""

    flat: np.ndarray  # (total,) int32
    offsets: np.ndarray  # (n * C + 1,) int64

    @classmethod
    def from_comparisons(
        cls, comps: pd.DataFrame, tokenizer, special: lora.SpecialIds, max_length: int = lora.MAX_LENGTH
    ) -> Tokens:
        cands = lora.candidate_chat_texts(comps)
        if len(cands) != C * len(comps):
            raise ValueError("every comparison must have all its candidates")
        seqs = [
            lora.truncate(ids, special, max_length)
            for ids in lora.tokenize(tokenizer, cands["text"].tolist())
        ]
        lengths = np.array([len(s) for s in seqs])
        return cls(np.concatenate(seqs).astype(np.int32), np.concatenate([[0], np.cumsum(lengths)]))

    def __len__(self) -> int:
        return (len(self.offsets) - 1) // C

    def lengths(self) -> np.ndarray:
        """(n, C) number of tokens of each candidate."""
        return np.diff(self.offsets).reshape(-1, C)

    def sequences(self, rows: np.ndarray) -> list[np.ndarray]:
        """The ``C`` sequences of each comparison in ``rows``, comparison by comparison."""
        return [
            self.flat[self.offsets[k] : self.offsets[k + 1]] for i in rows for k in range(C * i, C * i + C)
        ]


@dataclass(frozen=True)
class Group:
    """Comparisons of one group with their tokens, answers and annotators (``role`` for dev users)."""

    comparison_id: np.ndarray
    annotator_id: np.ndarray
    role: np.ndarray
    chosen: np.ndarray
    tokens: Tokens


def eval_users(splits: Splits, n_comparisons: int, seed: int) -> list[str]:
    """A fixed subset of the eligible dev users with at least ``n_comparisons`` comparisons in total."""
    ann = splits.annotators
    ann = ann[(ann["group"] == "dev") & ann["eligible"]].sort_values("annotator_id")
    ann = ann.iloc[np.random.default_rng(seed).permutation(len(ann))]
    take = np.searchsorted(ann["n_comparisons"].cumsum().to_numpy(), n_comparisons) + 1
    return sorted(ann["annotator_id"].iloc[:take])


def load_group(
    splits: Splits, keep: pd.Series, tokenizer, special: lora.SpecialIds, max_length: int = lora.MAX_LENGTH
) -> Group:
    comps = splits.comparisons[keep].sort_values("comparison_id", ignore_index=True)
    text = load_comparisons(columns=["comparison_id", "prompt", *RESPONSE_COLS, "chosen"])
    text = text.set_index("comparison_id").loc[comps["comparison_id"]].reset_index()
    return Group(
        comps["comparison_id"].to_numpy(),
        comps["annotator_id"].to_numpy(),
        comps["role"].to_numpy(),
        text["chosen"].to_numpy(dtype=np.intp),
        Tokens.from_comparisons(text, tokenizer, special, max_length),
    )


def step_batches(
    lengths: np.ndarray, batch: int, micro: int, rng: np.random.Generator, group: int = 64
) -> list[list[np.ndarray]]:
    """One epoch: a list of steps, each a list of micro-batches of row indices.

    Rows are shuffled, then sorted by length within chunks of ``group`` steps, so that the
    comparisons of a micro-batch have similar lengths; the steps are shuffled again.
    """
    perm = rng.permutation(len(lengths))
    steps = []
    for start in range(0, len(perm), batch * group):
        chunk = perm[start : start + batch * group]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        steps.extend(chunk[i : i + batch] for i in range(0, len(chunk), batch))
    steps = [steps[i] for i in rng.permutation(len(steps))]
    return [[s[i : i + micro] for i in range(0, len(s), micro)] for s in steps]


# --------------------------------------------------------------------------------------------------
# Head
# --------------------------------------------------------------------------------------------------


class Head(torch.nn.Module):
    """The shared model's head on scaled, centered features: ``b_j + (w_bar + D_u) . (A x_j)``."""

    def __init__(self, A: np.ndarray, W: np.ndarray, b: np.ndarray, rms: float, slot_intercepts: bool):
        super().__init__()
        w_bar = W.mean(axis=0)
        self.A = torch.nn.Parameter(torch.tensor(A, dtype=torch.float32))
        self.w_bar = torch.nn.Parameter(torch.tensor(w_bar, dtype=torch.float32))
        self.D = torch.nn.Embedding.from_pretrained(
            torch.tensor(W - w_bar, dtype=torch.float32), freeze=False, sparse=True
        )
        self.b = torch.nn.Parameter(torch.tensor(b, dtype=torch.float32), requires_grad=slot_intercepts)
        self.scale = 1.0 / rms

    def features(self, h: torch.Tensor) -> torch.Tensor:
        """(m, C, d) hidden states -> (m, C, K) features."""
        return ((h - h.mean(dim=1, keepdim=True)) * self.scale) @ self.A.T

    def forward(self, h: torch.Tensor, user: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits (m, C) and the users' offsets (m, K)."""
        d = self.D(user)
        return torch.einsum("mck,mk->mc", self.features(h), self.w_bar + d) + self.b, d

    def weights(self) -> np.ndarray:
        return (self.w_bar + self.D.weight).detach().cpu().double().numpy()

    def numpy(self) -> dict[str, np.ndarray]:
        return {
            "A": self.A.detach().cpu().numpy(),
            "w_bar": self.w_bar.detach().cpu().numpy(),
            "D": self.D.weight.detach().cpu().numpy(),
            "b": self.b.detach().cpu().numpy(),
            "scale": np.array(self.scale),
        }


def warm_start(train: Group, n_users: int, user: np.ndarray, cfg: lora.LoraConfig, log=print) -> Head:
    """The factor model fitted on the frozen-Qwen features of the train comparisons, as a ``Head``."""
    E = lora.load_encoder_embeddings(train.comparison_id, "qwen")
    X = E - E.mean(axis=1, keepdims=True)
    rms = float(np.sqrt(np.einsum("ncd,ncd->", X, X, dtype=np.float64) / (X.shape[0] * X.shape[1])))
    del X
    t0 = time.time()
    fit = fit_factor_model(
        E,
        train.chosen,
        user,
        cfg.K,
        cfg.lam,
        n_users=n_users,
        seed=cfg.seed,
        slot_intercepts=cfg.slot_intercepts,
    )
    log(f"warm start: factor model on frozen Qwen, loss {fit.info.loss:.4f}, {fit.info.n_iter} iterations, "
        f"converged {fit.info.converged} ({time.time() - t0:.0f}s)")  # fmt: skip
    # fit.W applies to raw features; the head works on features divided by rms.
    return Head(fit.A, fit.W * rms, fit.b, rms, cfg.slot_intercepts)


# --------------------------------------------------------------------------------------------------
# Evaluation on dev users
# --------------------------------------------------------------------------------------------------


def encode(model, tokens: Tokens, pad: int, batch_tokens: int = 32_768) -> torch.Tensor:
    """Hidden states (n, C, d) of every candidate, float32 on the model's device, batched by length."""
    seq_len = tokens.lengths().ravel()
    order = np.argsort(-seq_len, kind="stable")
    seqs = [tokens.flat[tokens.offsets[k] : tokens.offsets[k + 1]] for k in order]
    out = torch.empty(len(seqs), lora.DIM, device=next(model.parameters()).device)
    i = 0
    with torch.inference_mode():
        while i < len(seqs):
            size = max(1, batch_tokens // int(seq_len[order[i]]))
            out[torch.as_tensor(order[i : i + size], device=out.device)] = lora.pooled(
                model, seqs[i : i + size], pad
            )
            i += size
    return out.reshape(len(tokens), C, lora.DIM)


def evaluate(model, head: Head, dev: Group, pad: int, prior_eps: float) -> dict[str, float]:
    """Mean per-user test log-likelihood and accuracy of dev users: prior mean, and MAP on the pool."""
    was_training = model.training
    model.eval()
    H = encode(model, dev.tokens, pad)
    model.train(was_training)
    with torch.no_grad():
        Z = head.features(H).double().cpu().numpy()
    b = head.b.detach().cpu().double().numpy()
    prior = Prior.from_weights(head.weights(), prior_eps)
    rows = []
    for u in np.unique(dev.annotator_id):
        pool, test = (
            (dev.annotator_id == u) & (dev.role == "pool"),
            (dev.annotator_id == u) & (dev.role == "test"),
        )
        w = map_estimate(Z[pool], dev.chosen[pool], prior, offset=b)
        rows.append(
            [
                log_likelihood(prior.mean, Z[test], dev.chosen[test], offset=b) / test.sum(),
                log_likelihood(w, Z[test], dev.chosen[test], offset=b) / test.sum(),
                top1_accuracy(prior.mean, Z[test], dev.chosen[test], offset=b),
                top1_accuracy(w, Z[test], dev.chosen[test], offset=b),
            ]
        )
    return dict(zip(["ll_k0", "ll_pool", "acc_k0", "acc_pool"], np.mean(rows, axis=0).tolist(), strict=True))


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------


def _cosine(warmup: int, total: int):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    return factor


def _fresh(out_dir: Path) -> Path:
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    return tmp


def _replace(out_dir: Path, tmp: Path) -> None:
    """Move ``tmp`` to ``out_dir``, replacing it as a whole."""
    old = out_dir.with_name(out_dir.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out_dir.exists():
        out_dir.rename(old)
    tmp.rename(out_dir)
    shutil.rmtree(old, ignore_errors=True)


def save(out_dir: Path, model, head: Head, meta: dict) -> None:
    """Adapter, head and meta.json into ``out_dir``, replacing it as a whole (via a temporary folder)."""
    tmp = _fresh(out_dir)
    model.save_pretrained(tmp / "adapter")
    np.savez(tmp / "head.npz", **head.numpy())
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    _replace(out_dir, tmp)


def checkpoint_dir(out_dir: Path) -> Path:
    return out_dir.with_name(out_dir.name + ".ckpt")


def save_checkpoint(
    out_dir: Path, model, head: Head, optimizers: list, schedulers: list, state: dict
) -> None:
    """Everything needed to resume: trainable weights, optimizer and schedule states, RNG, and
    ``state`` (JSON: the step reached, the dev curve, the run's fingerprint)."""
    tmp = _fresh(checkpoint_dir(out_dir))
    tensors = {
        "lora": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
        "head": {k: v.cpu() for k, v in head.state_dict().items()},
        "optimizers": [o.state_dict() for o in optimizers],
        "schedulers": [s.state_dict() for s in schedulers],
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    torch.save(tensors, tmp / "state.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    _replace(checkpoint_dir(out_dir), tmp)


def load_checkpoint(out_dir: Path, fingerprint: dict) -> tuple[dict, dict] | None:
    """``(tensors, state)`` of the run's checkpoint, or ``None``; raises if it is from another run."""
    path = checkpoint_dir(out_dir)
    if not (path / "state.json").exists():
        return None
    state = json.loads((path / "state.json").read_text())
    # A config field added after the checkpoint was written counts as its default.
    defaults = {f.name: f.default for f in fields(lora.LoraConfig) if f.default is not MISSING}
    state["fingerprint"]["config"] = {**defaults, **state["fingerprint"]["config"]}
    if state["fingerprint"] != fingerprint:
        raise RuntimeError(f"{path} is the checkpoint of another run (config or split changed): delete it")
    return torch.load(path / "state.pt", map_location="cpu", weights_only=False), state


def restore(tensors: dict, model, head: Head, optimizers: list, schedulers: list) -> None:
    missing = set(tensors["lora"]) ^ {n for n, p in model.named_parameters() if p.requires_grad}
    if missing:
        raise RuntimeError(f"checkpoint and model differ on {sorted(missing)[:3]}")
    model.load_state_dict(tensors["lora"], strict=False)
    head.load_state_dict(tensors["head"])
    for o, s in zip(optimizers, tensors["optimizers"], strict=True):
        o.load_state_dict(s)
    for sch, s in zip(schedulers, tensors["schedulers"], strict=True):
        sch.load_state_dict(s)
    torch.set_rng_state(tensors["rng_cpu"])
    if tensors["rng_cuda"]:
        torch.cuda.set_rng_state_all(tensors["rng_cuda"])


def train(
    cfg: lora.LoraConfig,
    out_dir: Path,
    max_steps: int | None = None,
    time_budget: float | None = None,
    log=print,
) -> dict | None:
    """Train (or resume from ``<out>.ckpt/``) and return the kept adapter's meta. Returns ``None`` when
    ``time_budget`` seconds run out first, after saving a checkpoint."""
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    splits = load_splits()
    tokenizer = lora.load_tokenizer()
    special = lora.special_ids(tokenizer)
    comps = splits.comparisons
    train_set = load_group(splits, comps["group"] == "train", tokenizer, special, cfg.max_length)
    dev_ids = eval_users(splits, cfg.eval_comparisons, cfg.seed)
    dev = load_group(
        splits,
        (comps["group"] == "dev") & comps["annotator_id"].isin(dev_ids),
        tokenizer,
        special,
        cfg.max_length,
    )
    if set(np.unique(train_set.annotator_id)) & set(dev_ids):
        raise RuntimeError("a dev user is among the train users")
    users, user = np.unique(train_set.annotator_id, return_inverse=True)
    counts = np.bincount(user, minlength=len(users))
    n = len(train_set.chosen)
    log(f"{n:,} train comparisons from {len(users)} users; {len(dev.chosen):,} dev comparisons from "
        f"{len(dev_ids)} users for early stopping ({time.time() - t0:.0f}s)")  # fmt: skip

    steps = []
    for _ in range(cfg.epochs):
        steps += step_batches(train_set.tokens.lengths().max(axis=1), cfg.batch_comparisons, cfg.micro_batch_comparisons, rng)  # fmt: skip
    factor = _cosine(max(1, round(cfg.warmup * len(steps))), len(steps))
    steps = steps[:max_steps]  # a trial run stops early on the schedule of the full run
    meta = {
        "config": asdict(cfg),
        "base_model": lora.BASE_MODEL,
        "base_revision": lora.BASE_REVISION,
        "text_format": lora.TEXT_FORMAT,
        "max_length": cfg.max_length,
        "data_revision": REVISION,
        "processing_version": PROCESSING_VERSION,
        "lang": load_split_config().lang,
        "split_sha256": split_sha256(splits),
        "n_train_comparisons": n,
        "n_train_users": len(users),
        "n_dev_eval_comparisons": len(dev.chosen),
        "n_dev_eval_users": len(dev_ids),
        "n_steps_planned": len(steps),
        "finished": False,
    }
    keys = ("config", "base_revision", "lang", "split_sha256", "n_steps_planned")
    fingerprint = json.loads(json.dumps({k: meta[k] for k in keys}))  # as stored (tuples become lists)
    resumed = load_checkpoint(out_dir, fingerprint)

    if resumed is None:
        head = warm_start(train_set, len(users), user, cfg, log)
    else:  # the warm start's shapes; the checkpoint overwrites every value
        K, scale = resumed[0]["head"]["A"].shape[0], resumed[1]["scale"]
        head = Head(
            np.zeros((K, lora.DIM)), np.zeros((len(users), K)), np.zeros(C), 1 / scale, cfg.slot_intercepts
        )
    model = lora.load_backbone(cfg=cfg)
    device = next(model.parameters()).device
    head.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    dense = [p for p in (head.A, head.w_bar, head.b) if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": cfg.lr_lora}, {"params": dense, "lr": cfg.lr_head}], weight_decay=0.0
    )
    opt_users = torch.optim.SparseAdam(list(head.D.parameters()), lr=cfg.lr_users)
    optimizers = [opt, opt_users]
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, factor) for o in optimizers]
    y_all = torch.as_tensor(train_set.chosen, device=device)
    u_all = torch.as_tensor(user, device=device)
    inv_count = torch.as_tensor(1.0 / counts, dtype=torch.float32, device=device)

    best_dir = out_dir.with_name(out_dir.name + "-best")  # the best checkpoint on the dev monitor
    if resumed is None:
        curve = [{"step": 0, "train_loss": None, **evaluate(model, head, dev, special.pad, cfg.prior_eps)}]
        log(f"step 0: {curve[-1]}")
        state = {"fingerprint": fingerprint, "scale": head.scale, "step": 0, "curve": curve,
                 "best": curve[0]["ll_pool"], "since_best": 0, "running": [], "seconds": 0.0}  # fmt: skip
        save(best_dir, model, head, {**meta, "best_step": 0, "dev_curve": curve})
    else:
        restore(resumed[0], model, head, optimizers, scheds)
        state = resumed[1]
        log(f"resumed from {checkpoint_dir(out_dir)} at step {state['step']}")
    del resumed
    curve, running = state["curve"], state["running"]
    seconds_before = state["seconds"]

    def checkpoint(step: int) -> None:
        state.update(step=step, seconds=seconds_before + time.time() - t0)
        save_checkpoint(out_dir, model, head, optimizers, scheds, state)

    start = step = state["step"]
    for step, micro_batches in enumerate(steps[start:], start=start + 1):
        size = sum(len(m) for m in micro_batches)
        total = 0.0
        for rows in micro_batches:
            h = lora.pooled(model, train_set.tokens.sequences(rows), special.pad).reshape(
                len(rows), C, lora.DIM
            )
            r = torch.as_tensor(rows, device=device)
            logits, d = head(h, u_all[r])
            nll = torch.nn.functional.cross_entropy(logits, y_all[r], reduction="sum")
            users_pen = (d.square().sum(1) * inv_count[u_all[r]]).sum()
            loss = (nll + cfg.lam / 2 * users_pen) / size
            loss.backward()
            total += nll.item()
        shared_pen = cfg.lam / 2 * (head.A.square().sum() + head.w_bar.square().sum()) / n
        shared_pen.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, cfg.max_grad_norm)
        for o in optimizers:
            o.step()
            o.zero_grad(set_to_none=True)
        for s in scheds:
            s.step()
        running.append(total / size)
        if step % 20 == 0:
            log(f"step {step}/{len(steps)}: train nll {np.mean(running[-20:]):.4f} ({time.time() - t0:.0f}s)")
        if step % cfg.eval_every == 0 or step == len(steps):
            curve.append({"step": step, "train_loss": float(np.mean(running[-cfg.eval_every :])),
                          **evaluate(model, head, dev, special.pad, cfg.prior_eps)})  # fmt: skip
            log(f"step {step}: {curve[-1]}")
            if curve[-1]["ll_pool"] > state["best"]:
                state.update(best=curve[-1]["ll_pool"], since_best=0)
                save(best_dir, model, head, {**meta, "best_step": step, "dev_curve": curve})
            else:
                state["since_best"] += 1
                if cfg.keep == "best" and state["since_best"] >= cfg.patience:
                    log(f"no improvement in {cfg.patience} evals: stopping")
                    break
            if step < len(steps):
                checkpoint(step)
        if time_budget is not None and time.time() - t0 > time_budget and step < len(steps):
            checkpoint(step)
            log(
                f"time budget of {time_budget:.0f}s used up at step {step}: checkpoint in {checkpoint_dir(out_dir)}"
            )
            return None
    best_step = json.loads((best_dir / "meta.json").read_text())["best_step"]
    done = {"dev_curve": curve, "best_step": best_step, "steps_done": step, "finished": True,
            "seconds": round(seconds_before + time.time() - t0),
            "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}  # fmt: skip
    if cfg.keep == "last":
        save(out_dir, model, head, {**meta, **done, "kept": "last"})
    else:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.copytree(best_dir, out_dir)
    for folder, kept in ((out_dir, cfg.keep), (best_dir, "best")):
        path = folder / "meta.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **done, "kept": kept}, indent=2) + "\n")
    shutil.rmtree(checkpoint_dir(out_dir), ignore_errors=True)
    log(
        f"best dev monitor ll_pool {state['best']:.5f} at step {best_step}; kept the {cfg.keep} adapter in {out_dir}"
    )
    return json.loads((out_dir / "meta.json").read_text())


def main() -> None:
    """``uv run train-lora``: train the LoRA reward model of configs/lora.toml on train users."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (smoke test, needs --out)")
    parser.add_argument("--out", type=Path, default=None, help="default: lora.adapter_dir()")
    parser.add_argument("--config", type=Path, default=None, help="another config (trial runs, needs --out)")
    parser.add_argument(
        "--time-budget", type=float, default=None,
        help=f"seconds; past it, save a checkpoint and exit with code {EXIT_UNFINISHED} (run again to resume)",
    )  # fmt: skip
    args = parser.parse_args()
    if (args.max_steps is not None or args.config is not None) and args.out is None:
        parser.error("a trial run (--max-steps, --config) must not write the main adapter: pass --out")
    cfg = lora.load_config(args.config)
    if train(cfg, args.out or lora.adapter_dir(), args.max_steps, args.time_budget) is None:
        sys.exit(EXIT_UNFINISHED)


if __name__ == "__main__":
    main()
