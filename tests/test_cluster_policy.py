"""The two groups and best-of-n, on synthetic users and a fake language model (no download)."""

import numpy as np
import pytest

from activepref.adapt import Prior, choice_probs
from activepref.cluster_policy import (
    REWARDS,
    best_of_n,
    check_table,
    cluster_users,
    nearest_center,
    rewards,
    score_users,
    summarize_picks,
)
from activepref.experiment import UserData
from activepref.selection import QuestionSet

K, D = 3, 12


@pytest.fixture(scope="module")
def world():
    """Two planted groups of users with opposite tastes along the first direction."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((K, D))
    centers = np.array([[3.0, 0.5, 0.0], [-3.0, 0.5, 0.0]])
    truth = rng.integers(0, 2, size=260)
    truth[:200] = rng.permutation(
        np.repeat([0, 1], [130, 70])
    )  # train: 130 users in one group, 70 in the other
    W = centers[truth] + 0.5 * rng.standard_normal((260, K))
    prior = Prior.from_weights(W[:200])

    def user(i: int) -> UserData:
        E = rng.standard_normal((80, 4, D))
        E /= np.linalg.norm(E, axis=-1, keepdims=True)
        Z = E @ A.T
        chosen = (rng.random((80, 1)) > choice_probs(W[i], Z).cumsum(axis=1)).sum(axis=1)
        q = [
            QuestionSet(np.arange(s.start, s.stop), Z[s], np.ones((40, 4), bool))
            for s in (slice(0, 40), slice(40, 80))
        ]
        return UserData(f"u{i}", q[0], chosen[:40], q[1], chosen[40:])

    return A, W[:200], truth, prior, [user(i) for i in range(200, 260)]


def test_clustering_finds_the_planted_groups_and_names_the_larger_one_a(world):
    _, W, truth, prior, _ = world
    groups = cluster_users(W, prior, k=2)
    a, b = groups.pair
    assert groups.sizes[a] == 130 and groups.sizes[b] == 70 and groups.distance > 2
    weights = groups.weights(prior)
    assert set(weights) == set(REWARDS)
    np.testing.assert_allclose(weights["A"], W[truth[:200] == 0].mean(axis=0))
    np.testing.assert_allclose(weights["global"], W.mean(axis=0))
    assert (
        nearest_center(weights["A"], groups, prior) == a and nearest_center(weights["B"], groups, prior) == b
    )
    # Same groups in another basis of the shared model (w -> M^-T w).
    M = np.random.default_rng(1).standard_normal((K, K)) + 2 * np.eye(K)
    W2 = W @ np.linalg.inv(M)
    moved = cluster_users(W2, Prior.from_weights(W2), k=2)
    assert sorted(moved.sizes) == [70, 130] and moved.distance == pytest.approx(groups.distance)


def test_with_more_clusters_the_two_most_distant_are_kept(world):
    _, W, _, prior, _ = world
    groups = cluster_users(W, prior, k=4)
    assert len(groups.sizes) == 4 and groups.sizes.sum() == 200
    assert groups.distance >= cluster_users(W, prior, k=2).distance  # splitting further only spreads centers
    assert groups.sizes[groups.pair[0]] >= groups.sizes[groups.pair[1]]


def test_a_group_reward_predicts_its_members_better_than_the_global_and_the_other(world):
    _, W, _, prior, users = world
    groups = cluster_users(W, prior, k=2)
    per_user = score_users(users, prior, groups)
    assert len(per_user) == len(users) and set(per_user["group"]) == {"A", "B"}
    table = check_table(per_user, n_boot=500).set_index(["users", "metric", "contrast"])
    for contrast in ("own vs global", "own vs other"):
        row = table.loc[("A and B", "log_lik", contrast)]
        assert row["mean_diff"] > 0 and row["p_value"] < 0.01
    # The other group's reward is the worst of the three.
    assert (
        per_user["log_lik_other"].mean() < per_user["log_lik_global"].mean() < per_user["log_lik_own"].mean()
    )
    assert {"group A", "group B"} <= set(table.index.get_level_values("users"))


def test_users_of_a_dropped_cluster_are_not_scored(world):
    _, W, _, prior, users = world
    groups = cluster_users(W, prior, k=4)
    per_user = score_users(users, prior, groups)
    assert 0 < len(per_user) < len(users)


def test_summarize_picks_on_a_hand_made_case():
    # Two prompts, three candidates; columns: A, B, global.
    R = np.array(
        [
            [[3.0, 0.0, 1.0], [0.0, 3.0, 1.2], [1.0, 1.0, 5.0]],  # A picks 0, B picks 1, global picks 2
            [[2.0, 2.0, 2.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],  # everyone picks 0
        ]
    )
    words = np.array([[10, 50, 30], [20, 5, 5]])
    s = summarize_picks(R, words)
    assert s["n_prompts"] == 2 and s["n_candidates"] == 3 and s["same_pick_if_random"] == pytest.approx(1 / 3)
    assert s["same_pick"] == {"A = B": 0.5, "A = global": 0.5, "B = global": 0.5}
    assert s["mean_words"]["A"] == 15 and s["mean_words"]["B"] == 35 and s["mean_words"]["global"] == 25
    t = s["standardized_reward"]
    for judge in REWARDS:  # a reward's own pick is the best pick under that reward
        assert t[judge][judge] == max(t[picker][judge] for picker in REWARDS)
    assert t["B"]["A"] < t["A"]["A"]


def test_best_of_n_scores_every_candidate_with_the_right_text(world):
    A, W, _, prior, _ = world
    groups = cluster_users(W, prior, k=2)
    weights = groups.weights(prior)
    rng = np.random.default_rng(2)
    seen = []

    def generate(prompt, n):
        return [f"{prompt} answer {i}" if i else "" for i in range(n)]  # one empty answer

    def encode(texts):
        seen.extend(texts)
        return rng.standard_normal((len(texts), D))

    candidates, summary = best_of_n(["p0", "p1", "p2"], generate, encode, A, weights, n=5, prefix="query: ")
    assert len(candidates) == 15 and summary["n_prompts"] == 3 and summary["n_candidates"] == 5
    assert seen[0] == "query: p0  " and seen[1] == "query: p0 p0 answer 1"
    assert (candidates.groupby("prompt_index")[[f"picked_by_{r}" for r in REWARDS]].sum() == 1).all().all()
    best = candidates.loc[candidates.groupby("prompt_index")["reward_A"].idxmax()]
    assert best["picked_by_A"].all()
    E = rng.standard_normal((4, D))
    np.testing.assert_allclose(rewards(E, A, weights)[:, 2], E @ A.T @ prior.mean)
