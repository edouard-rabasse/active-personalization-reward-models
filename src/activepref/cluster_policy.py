"""Two groups of users with opposite tastes, and what a policy steered by each group's reward picks.

    uv run cluster-policy check --group dev          # on recorded choices, no generation
    uv run cluster-policy generate --n-prompts 200   # best-of-n with a small language model (GPU)

The train users' weight vectors are clustered with k-means, in the metric of the prior (so the
result does not depend on the basis of the shared model), and the two clusters whose centers are
furthest apart are kept: groups A and B. Each group's reward is its center, ``r_c(x, y) = w_c . A e``;
the global reward uses the mean weight vector of all train users.

``check`` asks whether the groups are real, on choices the clustering never saw. Each dev or test
user is assigned to the nearest center from the MAP estimate of their *pool*, then their *test*
comparisons are scored under their own group's reward, the global reward and the other group's.
If the groups mean something, the order is own > global > other.

``generate`` is best-of-n: a small language model writes ``n`` answers to a prompt, and each reward
keeps its favourite. A reward's own pick scores at least as high under that reward as any other
pick, by construction, so that comparison proves nothing. What is informative, and reported, is how
often the groups pick different answers, how far apart the picks are under each reward (in standard
deviations of the candidates of the prompt) and how the picked answers differ in length.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

from activepref.adapt import Prior, log_likelihood, map_estimate, top1_accuracy
from activepref.experiment import UserData
from activepref.stats import paired_test

ROOT = Path(__file__).resolve().parents[2]
REWARDS = ("A", "B", "global")
GENERATOR = "Qwen/Qwen2.5-0.5B-Instruct"


# --------------------------------------------------------------------------------------------------
# The two groups
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Groups:
    """``centers`` (k, K): every cluster's mean weight vector. ``pair``: the two kept, A then B.
    ``sizes`` (k,): train users per cluster. ``distance``: between A and B, in prior standard deviations."""

    centers: np.ndarray
    pair: tuple[int, int]
    sizes: np.ndarray
    distance: float

    def weights(self, prior: Prior) -> dict[str, np.ndarray]:
        """The weight vector of each reward: groups A and B, and the global mean."""
        a, b = self.pair
        return {"A": self.centers[a], "B": self.centers[b], "global": prior.mean}


def _whiten(W: np.ndarray, prior: Prior) -> np.ndarray:
    """Coordinates in which the prior is a unit ball: Euclidean distance there is Mahalanobis."""
    return (np.atleast_2d(W) - prior.mean) @ np.linalg.cholesky(prior.precision)


def cluster_users(W_train: np.ndarray, prior: Prior, k: int = 2, seed: int = 0) -> Groups:
    """k-means on the train weights; A and B are the two clusters with the most distant centers.

    A is the larger of the two, so the labels do not depend on the order k-means returns.
    """
    X = _whiten(W_train, prior)
    _, labels = kmeans2(X, k, minit="++", seed=seed, iter=100)
    sizes = np.bincount(labels, minlength=k)
    if (sizes == 0).any():
        raise ValueError(f"k-means left a cluster empty (sizes {sizes.tolist()}); use a smaller k.")
    centers = np.stack([W_train[labels == c].mean(axis=0) for c in range(k)])
    dist = np.linalg.norm(_whiten(centers, prior)[:, None] - _whiten(centers, prior)[None], axis=-1)
    a, b = map(int, np.unravel_index(dist.argmax(), dist.shape))
    if sizes[b] > sizes[a]:
        a, b = b, a
    return Groups(centers, (a, b), sizes, float(dist[a, b]))


def nearest_center(w: np.ndarray, groups: Groups, prior: Prior) -> int:
    """Index of the cluster whose center is closest to ``w`` (any of the k, not only A and B)."""
    d = np.linalg.norm(_whiten(groups.centers, prior) - _whiten(w, prior), axis=-1)
    return int(d.argmin())


# --------------------------------------------------------------------------------------------------
# Check on recorded choices
# --------------------------------------------------------------------------------------------------


def score_users(users: Sequence[UserData], prior: Prior, groups: Groups) -> pd.DataFrame:
    """One row per user assigned to A or B: their test accuracy and log-likelihood under the reward
    of their own group, the global reward and the other group's reward.

    The assignment only uses the user's pool; the scores only use their test comparisons.
    """
    weights = groups.weights(prior)
    rows = []
    for user in users:
        w_hat = map_estimate(user.pool.Z, user.pool_chosen, prior, user.pool.mask, offset=user.pool.offset)
        center = nearest_center(w_hat, groups, prior)
        if center not in groups.pair:
            continue
        own, other = ("A", "B") if center == groups.pair[0] else ("B", "A")
        row = {"user_id": user.user_id, "group": own}
        test = (user.test.Z, user.test_chosen, user.test.mask, user.test.offset)
        for name, w in (("own", weights[own]), ("global", weights["global"]), ("other", weights[other])):
            row[f"accuracy_{name}"] = float(top1_accuracy(w, *test))
            row[f"log_lik_{name}"] = log_likelihood(w, *test) / len(user.test)
        rows.append(row)
    return pd.DataFrame(rows)


def check_table(per_user: pd.DataFrame, n_boot: int = 10_000) -> pd.DataFrame:
    """Own reward against the global and the other group's, per metric: paired tests over users."""
    rows = []
    for subset, frame in (("A and B", per_user), *per_user.groupby("group")):
        for metric in ("accuracy", "log_lik"):
            for reference in ("global", "other"):
                test = paired_test(frame[f"{metric}_own"], frame[f"{metric}_{reference}"], n_boot=n_boot)
                rows.append(
                    {
                        "users": subset if subset == "A and B" else f"group {subset}",
                        "metric": metric,
                        "contrast": f"own vs {reference}",
                        "mean_own": frame[f"{metric}_own"].mean(),
                        "mean_reference": frame[f"{metric}_{reference}"].mean(),
                        **test,
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# Best-of-n
# --------------------------------------------------------------------------------------------------


def rewards(E: np.ndarray, A: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Reward of each candidate under each of ``REWARDS``: ``E`` (..., d) -> (..., 3)."""
    Z = np.asarray(E, dtype=np.float64) @ np.asarray(A, dtype=np.float64).T
    return np.stack([Z @ weights[name] for name in REWARDS], axis=-1)


def summarize_picks(R: np.ndarray, n_words: np.ndarray) -> dict:
    """What each reward picks among the candidates of each prompt.

    ``R`` (P, n, 3): rewards of the ``n`` candidates of ``P`` prompts under ``REWARDS``.
    ``n_words`` (P, n): their lengths. Rewards are standardized within each prompt, so
    ``standardized_reward[picker][judge]`` reads: the answer picked by ``picker`` sits that many
    standard deviations above the average candidate, as judged by ``judge``. The diagonal is the
    largest of its column by construction; the off-diagonal entries say how much one group loses
    when another reward chooses for it.
    """
    R, n_words = np.asarray(R, dtype=np.float64), np.asarray(n_words)
    P = len(R)
    std = R.std(axis=1, keepdims=True)
    S = (R - R.mean(axis=1, keepdims=True)) / np.where(std > 0, std, 1.0)
    picks = R.argmax(axis=1)  # (P, 3)
    rows = np.arange(P)
    same = {
        f"{a} = {b}": float((picks[:, i] == picks[:, j]).mean())
        for i, a in enumerate(REWARDS)
        for j, b in enumerate(REWARDS)
        if i < j
    }
    table = {
        picker: {judge: float(S[rows, picks[:, i], j].mean()) for j, judge in enumerate(REWARDS)}
        for i, picker in enumerate(REWARDS)
    }
    corr = np.mean([np.corrcoef(S[p, :, 0], S[p, :, 1])[0, 1] for p in range(P)])
    return {
        "n_prompts": P,
        "n_candidates": R.shape[1],
        "same_pick": same,
        "same_pick_if_random": 1 / R.shape[1],
        "reward_correlation_A_B": float(corr),
        "standardized_reward": table,
        "mean_words": {
            **{name: float(n_words[rows, picks[:, i]].mean()) for i, name in enumerate(REWARDS)},
            "all candidates": float(n_words.mean()),
        },
    }


def qwen_generator(model_name: str = GENERATOR, device: str | None = None, max_new_tokens: int = 200):
    """``generate(prompt, n) -> n answers`` sampled from a small instruction-tuned language model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()

    def generate(prompt: str, n: int) -> list[str]:
        chat = [{"role": "user", "content": prompt}]
        ids = tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        ids = ids.to(device)
        with torch.inference_mode():
            out = model.generate(
                **ids, do_sample=True, temperature=1.0, top_p=0.95, max_new_tokens=max_new_tokens,
                num_return_sequences=n, pad_token_id=tokenizer.eos_token_id,
            )  # fmt: skip
        new = out[:, ids["input_ids"].shape[1] :]
        return [text.strip() for text in tokenizer.batch_decode(new, skip_special_tokens=True)]

    return generate


def best_of_n(
    prompts: Sequence[str],
    generate: Callable[[str, int], list[str]],
    encode: Callable[[list[str]], np.ndarray],
    A: np.ndarray,
    weights: dict[str, np.ndarray],
    n: int = 8,
    prefix: str = "query: ",
) -> tuple[pd.DataFrame, dict]:
    """Generate ``n`` answers per prompt, score them under each reward, and summarize the picks.

    ``encode`` maps texts to embeddings in the format the shared model was fitted on: ``prefix +
    prompt + " " + response``. Returns one row per candidate and the summary of ``summarize_picks``.
    An empty answer is replaced by a single space so that it still has an embedding.
    """
    rows, R, n_words = [], [], []
    for p, prompt in enumerate(prompts):
        answers = [a or " " for a in generate(prompt, n)]
        r = rewards(encode([f"{prefix}{prompt} {a}" for a in answers]), A, weights)
        R.append(r)
        n_words.append([len(a.split()) for a in answers])
        picked = r.argmax(axis=0)
        for c, answer in enumerate(answers):
            row = {"prompt_index": p, "candidate": c, "prompt": prompt, "response": answer}
            row |= {f"reward_{name}": r[c, j] for j, name in enumerate(REWARDS)}
            row |= {f"picked_by_{name}": bool(picked[j] == c) for j, name in enumerate(REWARDS)}
            rows.append(row)
    return pd.DataFrame(rows), summarize_picks(np.stack(R), np.array(n_words))


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------


def _setup(variant: str, k: int, seed: int):
    from activepref.shared_model import load_shared_model
    from activepref.splits import lang_suffix

    if lang_suffix():
        raise ValueError(
            "the cluster policy is English only (its prompts are English): unset ACTIVEPREF_LANG"
        )
    model = load_shared_model(variant=variant)
    prior = model.prior()
    return model, prior, cluster_users(model.W, prior, k, seed)


def _describe(groups: Groups) -> dict:
    a, b = groups.pair
    return {
        "k": len(groups.sizes),
        "cluster_sizes": groups.sizes.tolist(),
        "train_users_A": int(groups.sizes[a]),
        "train_users_B": int(groups.sizes[b]),
        "distance_A_B_in_prior_sd": round(groups.distance, 4),
    }


def run_check(
    group: str, variant: str = "base", k: int = 2, seed: int = 0, min_per_side: int | None = None
) -> None:
    from activepref.choices import held_out_users
    from activepref.shared_model import encoder_kwargs

    model, prior, groups = _setup(variant, k, seed)
    users = [
        u.project(model.A, model.b)
        for u in held_out_users(group, min_per_side=min_per_side, **encoder_kwargs(variant))
    ]
    per_user = score_users(users, prior, groups)
    table = check_table(per_user)
    out = ROOT / "results" / ("cluster_policy" if variant == "base" else f"cluster_policy_{variant}") / group
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "check.csv", index=False, float_format="%.6g")  # aggregates only, no user IDs
    summary = {
        "group": group,
        **_describe(groups),
        "users_scored": len(per_user),
        "users_in_A": int((per_user["group"] == "A").sum()),
        "users_in_B": int((per_user["group"] == "B").sum()),
        "users_in_other_clusters": len(users) - len(per_user),
    }
    (out / "check.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=2))
    print(table.round(4).to_string(index=False))


def run_generate(args: argparse.Namespace) -> None:
    from activepref.data import data_dir, load_comparisons
    from activepref.embeddings import PREFIX, E5Encoder

    model, prior, groups = _setup(args.variant, args.k, args.seed)
    comps = load_comparisons(lang="en", columns=["prompt", "turn", "is_pregenerated_first_prompt"])
    pool = comps.loc[(comps["turn"] == 1) & comps["is_pregenerated_first_prompt"], "prompt"]
    pool = pool.dropna().drop_duplicates().sort_values()
    prompts = pool.sample(n=args.n_prompts, random_state=args.seed).tolist()
    generate = qwen_generator(args.model, args.device, args.max_new_tokens)
    encoder = E5Encoder(args.device)
    candidates, summary = best_of_n(
        prompts, generate, encoder, model.A, groups.weights(prior), args.n_candidates, PREFIX
    )
    summary = {"generator": args.model, "max_new_tokens": args.max_new_tokens, **_describe(groups), **summary}
    name = "cluster_policy" if args.variant == "base" else f"cluster_policy_{args.variant}"
    out, private = ROOT / "results" / name, data_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(private / "best_of_n.parquet", index=False)  # every generated answer
    (out / "best_of_n.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"All candidates: {private / 'best_of_n.parquet'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two groups of users and the answers their rewards pick.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "generate"):
        p = sub.add_parser(name)
        p.add_argument("--variant", default="base", help="shared model variant (base or slots)")
        p.add_argument("--k", type=int, default=2, help="number of clusters; the two most distant are kept")
        p.add_argument("--seed", type=int, default=0)
    sub.choices["check"].add_argument("--group", choices=["dev", "test"], required=True)
    sub.choices["check"].add_argument(
        "--min-per-side", type=int, default=None, help="default: eligible users"
    )
    g = sub.choices["generate"]
    g.add_argument("--n-prompts", type=int, default=200)
    g.add_argument("--n-candidates", type=int, default=8)
    g.add_argument("--max-new-tokens", type=int, default=200)
    g.add_argument("--model", default=GENERATOR)
    g.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args()
    if args.command == "check":
        run_check(args.group, args.variant, args.k, args.seed, args.min_per_side)
    else:
        run_generate(args)


if __name__ == "__main__":
    main()
