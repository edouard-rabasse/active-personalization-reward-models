"""Choosing, saving and loading the shared model, on synthetic users drawn from the model itself."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from activepref import shared_model as M
from activepref import splits as S
from activepref.choices import Choices, HeldOutUser
from activepref.synthetic import make_population

K_TRUE, N_TRAIN, N_DEV, N_Q = 2, 120, 20, 50
CFG = M.ModelConfig(seed=0, K=(1, 2), lam=(0.3, 1.0), global_lam=(1.0,))
INPUTS = {
    "embeddings": "fake/e5",
    "split_sha256": "abc",
    "config": {"seed": 0},
}


def _choices(pop, user: int, rows: slice) -> Choices:
    E = pop.E[user, rows].astype(np.float32)
    n = len(E)
    return Choices(
        comparison_id=np.array([f"{user}-{i}" for i in range(n)]),
        annotator_id=np.full(n, f"u{user:03d}"),
        chosen=pop.chosen[user, rows],
        E=E,
        n_tokens=np.random.default_rng(user).integers(10, 1000, (n, 4)).astype(np.float64),
    )


def _concat(parts: list[Choices]) -> Choices:
    return Choices(*(np.concatenate([getattr(p, f) for p in parts]) for f in Choices.__dataclass_fields__))


@pytest.fixture(scope="module")
def data():
    pop = make_population(np.random.default_rng(0), n_users=N_TRAIN + N_DEV, n_questions=N_Q, K=K_TRUE, d=16)
    train = _concat([_choices(pop, u, slice(None)) for u in range(N_TRAIN)])
    dev = [
        HeldOutUser(f"u{u:03d}", _choices(pop, u, slice(0, 25)), _choices(pop, u, slice(25, None)))
        for u in range(N_TRAIN, N_TRAIN + N_DEV)
    ]
    return train, dev


@pytest.fixture(scope="module")
def selection(data):
    train, dev = data
    return M.select(train, dev, CFG, device="cpu", log=lambda _: None)


def test_every_candidate_is_scored(selection):
    t = selection.table
    assert len(t[t["model"] == "factor"]) == len(CFG.K) * len(CFG.lam)
    assert set(t["model"]) == {"factor", *M.baselines(False)}
    assert t["converged"].all()


def test_best_dev_likelihood_is_chosen(selection):
    factor = selection.table[selection.table["model"] == "factor"]
    best = factor.loc[factor["ll_pool"].idxmax()]
    assert (selection.model.K, selection.lam) == (best["K"], best["lam"])


def test_model_beats_baselines_on_synthetic_data(selection):
    t = selection.table.set_index("model")
    best = t.loc["factor"]["ll_pool"].max()
    assert best > t.loc["position", "ll_k0"] and best > t.loc["length", "ll_k0"]
    M.check_sanity_gate(selection.table, selection.model.K, selection.lam)


def test_sanity_gate_rejects_chance(selection):
    t = selection.table.copy()
    t.loc[t["model"] == "factor", "acc_pool"] = 0.25
    with pytest.raises(RuntimeError, match="Sanity gate"):
        M.check_sanity_gate(t, selection.model.K, selection.lam)


@pytest.fixture
def fake_inputs(monkeypatch):
    """Model checks against INPUTS instead of rebuilding the real split."""
    monkeypatch.setattr(M, "load_splits", lambda **kw: None)
    monkeypatch.setattr(M, "load_config", lambda *path: CFG)
    monkeypatch.setattr(M, "_inputs", lambda splits, cfg: INPUTS)


def test_save_and_load(selection, tmp_path, fake_inputs):
    out = tmp_path / "model"
    selection.model.save(out, INPUTS, {"lam": selection.lam, "K": 99}, selection.table)
    loaded = M.load_shared_model(out)  # the reserved key K is not overridden by the caller's meta
    np.testing.assert_array_equal(loaded.A, selection.model.A)
    np.testing.assert_array_equal(loaded.W, selection.model.W)
    np.testing.assert_array_equal(loaded.b, selection.model.b)
    np.testing.assert_allclose(loaded.prior().cov, selection.model.prior().cov)


def test_saving_again_replaces_every_file(selection, tmp_path, fake_inputs):
    out = tmp_path / "model"
    selection.model.save(out, INPUTS, {}, selection.table)
    selection.model.save(out, INPUTS, {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model"]
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "model.npz"]  # no stale selection.csv


def test_stale_model_is_refused(selection, tmp_path, fake_inputs, monkeypatch):
    selection.model.save(tmp_path / "m", INPUTS, {})
    monkeypatch.setattr(M, "_inputs", lambda splits, cfg: {**INPUTS, "split_sha256": "def"})
    with pytest.raises(ValueError, match="split_sha256"):
        M.load_shared_model(tmp_path / "m")
    assert M.load_shared_model(tmp_path / "m", check=False).K == selection.model.K


def test_split_fingerprint_sees_the_assignment():
    comps = pd.DataFrame(
        {"comparison_id": ["a", "b"], "group": ["train", "dev"], "role": [pd.NA, "pool"]}, dtype="string"
    )
    splits = S.Splits(pd.DataFrame(), comps)
    moved = S.Splits(pd.DataFrame(), comps.assign(role=[pd.NA, "test"]))
    shuffled = S.Splits(pd.DataFrame(), comps.iloc[::-1])
    digest = M._inputs(splits, CFG)["split_sha256"]
    assert digest != M._inputs(moved, CFG)["split_sha256"]
    assert digest == M._inputs(shuffled, CFG)["split_sha256"]


def test_non_converged_fits_are_never_chosen(data, monkeypatch):
    train, dev = data
    real_fit = M.fit_factor_model

    def fit(*args, **kwargs):
        out = real_fit(*args, **kwargs)
        if args[3] == 2:  # pretend every K = 2 fit stopped early
            out = dataclasses.replace(out, info=dataclasses.replace(out.info, converged=False))
        return out

    monkeypatch.setattr(M, "fit_factor_model", fit)
    assert M.select(train, dev, CFG, device="cpu", log=lambda _: None).model.K == 1


def test_fit_and_save_never_loads_test_users(data, tmp_path, monkeypatch):
    train, dev = data
    groups = []
    monkeypatch.setattr(M, "load_splits", lambda **kw: None)
    monkeypatch.setattr(M, "load_choices", lambda group, splits: groups.append(group) or train)
    monkeypatch.setattr(M, "held_out_users", lambda group, **kw: groups.append(group) or dev)
    monkeypatch.setattr(M, "_inputs", lambda splits, cfg: INPUTS)
    M.fit_and_save(tmp_path / "m", CFG, device="cpu")
    assert groups == ["train", "dev"]
    assert {"model.npz", "meta.json", "selection.csv"} == {p.name for p in (tmp_path / "m").iterdir()}


def test_config_file_parses():
    cfg = M.load_config()
    assert cfg.K == (4, 8, 16)  # pre-registered
    assert all(lam > 0 for lam in cfg.lam + cfg.global_lam)


def test_real_inputs_survive_a_save(selection, tmp_path, monkeypatch):
    """The config holds tuples, which meta.json reads back as lists: they must still compare equal."""
    comps = pd.DataFrame({"comparison_id": ["a"], "group": ["train"], "role": [pd.NA]}, dtype="string")
    splits = S.Splits(pd.DataFrame(), comps)
    monkeypatch.setattr(M, "load_splits", lambda **kw: splits)
    monkeypatch.setattr(M, "load_config", lambda *path: CFG)
    selection.model.save(tmp_path / "m", M._inputs(splits, CFG), {})
    assert M.load_shared_model(tmp_path / "m").K == selection.model.K


def test_interrupted_swap_falls_back_to_the_previous_model(selection, tmp_path, fake_inputs):
    out = tmp_path / "m"
    selection.model.save(out, INPUTS, {})
    out.rename(tmp_path / "m.old")  # what a crash between the two renames leaves
    assert M.load_shared_model(out).K == selection.model.K
    selection.model.save(out, INPUTS, {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m"]


def test_saved_weights_are_not_linked_to_users(selection, tmp_path, fake_inputs):
    selection.model.save(tmp_path / "m", INPUTS, {})
    with np.load(tmp_path / "m" / "model.npz") as f:
        assert set(f) == {"A", "W"}  # nothing per user; the slots variant adds b, one value per slot
    W, ordered = selection.model.W, selection.fit.W  # same rows, another order
    assert not np.array_equal(W, ordered)
    np.testing.assert_array_equal(np.sort(W, axis=0), np.sort(ordered, axis=0))
    assert np.all(np.diff(W[:, 0]) >= 0)  # the order comes from the values alone
    np.testing.assert_array_equal(M.unlink(ordered[::-1]), W)


# --------------------------------------------------------------------------------------------------
# The slots variant: the same model with slot intercepts, kept apart from the model of the plan
# --------------------------------------------------------------------------------------------------

CFG_SLOTS = dataclasses.replace(CFG, slot_intercepts=True)


def test_the_two_variants_have_separate_configs_and_folders():
    (base_cfg, base_dir), (slots_cfg, slots_dir) = M.VARIANTS["base"], M.VARIANTS["slots"]
    assert base_dir != slots_dir and base_cfg != slots_cfg
    base, slots = M.load_config(base_cfg), M.load_config(slots_cfg)
    assert not base.slot_intercepts and slots.slot_intercepts
    assert dataclasses.replace(slots, slot_intercepts=False) == base  # nothing else differs


def test_the_option_does_not_change_the_fingerprint_of_the_base_model(monkeypatch):
    # Models saved before the option existed have no such key in their config, and must still load.
    splits = S.Splits(
        annotators=pd.DataFrame(),
        comparisons=pd.DataFrame({"comparison_id": ["a"], "group": ["train"], "role": [pd.NA]}),
    )
    monkeypatch.setattr(M, "processed_dir", lambda: M.ROOT / "p")
    monkeypatch.setattr(M, "embeddings_dir", lambda: M.ROOT / "e")
    assert "slot_intercepts" not in M._inputs(splits, CFG)["config"]
    assert M._inputs(splits, CFG_SLOTS)["config"]["slot_intercepts"] is True


def test_slots_variant_fits_saves_and_loads_the_intercepts(tmp_path, monkeypatch):
    b = np.array([0.8, 0.2, -0.4, -0.6])
    rng = np.random.default_rng(3)
    pop = make_population(rng, n_users=N_TRAIN + N_DEV, n_questions=N_Q, K=K_TRUE, d=16, b=b)
    train = _concat([_choices(pop, u, slice(None)) for u in range(N_TRAIN)])
    dev = [
        HeldOutUser(f"u{u:03d}", _choices(pop, u, slice(0, 25)), _choices(pop, u, slice(25, None)))
        for u in range(N_TRAIN, N_TRAIN + N_DEV)
    ]
    quiet = {"device": "cpu", "log": lambda _: None}
    with_b, without = M.select(train, dev, CFG_SLOTS, **quiet), M.select(train, dev, CFG, **quiet)
    assert without.model.b is None
    np.testing.assert_allclose(with_b.model.b, b - b.mean(), atol=0.15)

    def best(sel, column="ll_pool"):
        return sel.table.loc[sel.table["model"] == "factor", column].max()

    assert best(with_b) > best(without)  # the data has a position bias, so modelling it helps
    # Every baseline of the slots variant has the intercepts, so "position" alone already beats chance.
    position = with_b.table[with_b.table["model"] == "position"].iloc[0]
    assert position["acc_k0"] > M.CHANCE + 0.05

    monkeypatch.setattr(M, "load_splits", lambda **kw: None)
    monkeypatch.setattr(M, "load_config", lambda *path: CFG_SLOTS)
    monkeypatch.setattr(M, "_inputs", lambda splits, cfg: INPUTS)
    with_b.model.save(tmp_path / "m", INPUTS, {})
    with np.load(tmp_path / "m" / "model.npz") as f:
        assert set(f) == {"A", "W", "b"}
    np.testing.assert_array_equal(M.load_shared_model(tmp_path / "m").b, with_b.model.b)
    # A model without intercepts cannot stand in for the slots variant.
    without.model.save(tmp_path / "plain", INPUTS, {})
    with pytest.raises(ValueError, match="no slot intercepts"):
        M.load_shared_model(tmp_path / "plain")


def test_model_folders_per_language():
    assert M.model_dir("base") == M.MODEL_DIR  # English keeps the committed folders
    assert M.model_dir("slots") == M.VARIANTS["slots"][1]
    assert M.model_dir("slots", "pt") == M.ROOT / "results" / "pt" / "shared_model_slots"


def test_fit_and_save_uses_the_language_split(data, tmp_path, monkeypatch):
    train, dev = data
    langs = []
    monkeypatch.setattr(M, "load_splits", lambda lang="en": langs.append(lang))
    monkeypatch.setattr(M, "load_choices", lambda group, splits: train)
    monkeypatch.setattr(M, "held_out_users", lambda group, **kw: dev)
    monkeypatch.setattr(M, "_inputs", lambda splits, cfg: INPUTS)
    M.fit_and_save(tmp_path / "m", CFG, device="cpu", lang="it")
    assert langs == ["it"]


def test_model_of_another_language_is_refused(selection, tmp_path, fake_inputs, monkeypatch):
    selection.model.save(tmp_path / "m", INPUTS, {})
    monkeypatch.setattr(
        M, "_inputs", lambda splits, cfg: {**INPUTS, "split_sha256": "en" if splits == "en" else "other"}
    )
    monkeypatch.setattr(M, "load_splits", lambda lang="en": lang)
    with pytest.raises(ValueError, match="--lang pt"):
        M.load_shared_model(tmp_path / "m", lang="pt")
