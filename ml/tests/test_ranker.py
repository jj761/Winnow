"""Ranker: loss maths, group sampling, feature alignment, attention, calibration, and a quick
end-to-end run on mini-MIND."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from winnow_core.features.spec import STATE_FEATURE_NAMES
from winnow_ml.eval.calibration import ece
from winnow_ml.eval.data import SplitData
from winnow_ml.features.build import build_features, features_dir, read_features
from winnow_ml.models import category_clf
from winnow_ml.models.calibration import fit_best, fit_platt, fit_temperature
from winnow_ml.models.ranker import Ranker, RankerConfig
from winnow_ml.models.towers import TowerConfig
from winnow_ml.train import ranker as rk
from winnow_ml.train import two_tower as tt
from winnow_ml.train.losses import ranker_loss


@pytest.fixture(autouse=True)
def one_thread() -> object:
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _split(labels: list[list[int]], imp_ids: list[int] | None = None) -> SplitData:
    lens = [len(x) for x in labels]
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    n = len(labels)
    return SplitData(
        processed=Path("."),
        split="train",
        imp_id=np.array(imp_ids or list(range(n)), dtype=np.int64),
        user_idx=np.arange(n, dtype=np.int32),
        time=np.zeros(n, dtype="datetime64[us]"),
        offsets=offsets,
        cand=np.arange(1, offsets[-1] + 1, dtype=np.int32),
        label=np.array([y for x in labels for y in x], dtype=np.int8),
    )


# ---------------------------------------------------------------- loss
def test_ranker_loss_is_listwise_softmax_plus_weighted_bce() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0], [1.0, 3.0, 0.0]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    total, lw, bce = ranker_loss(logits, valid, bce_weight=0.5)
    row0 = -(2.0 - torch.logsumexp(torch.tensor([2.0, 0.5]), 0))
    row1 = -(1.0 - torch.logsumexp(torch.tensor([1.0, 3.0, 0.0]), 0))
    assert float(lw) == pytest.approx(float((row0 + row1) / 2), rel=1e-6)
    y = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])
    z = torch.tensor([2.0, 0.5, 1.0, 3.0, 0.0])
    want_bce = F.binary_cross_entropy_with_logits(z, y)
    assert float(bce) == pytest.approx(float(want_bce), rel=1e-6)
    assert float(total) == pytest.approx(float(lw + 0.5 * bce), rel=1e-6)


# ---------------------------------------------------------------- groups
def test_groups_take_the_click_and_non_clicks_of_its_own_impression() -> None:
    sd = _split([[1, 0, 0, 0, 0, 0], [0, 1, 0], [0, 0], [1, 1]])  # last: no non-click
    gi = rk.group_index(sd)
    assert sorted(gi.click_row.tolist()) == [0, 7]  # imp 3's clicks have no non-click
    rows = rk.sample_groups(gi, 4, np.random.default_rng(0))
    imp = sd.imp_of_cand
    for r in rows:
        click, neg = r[0], r[1:]
        assert sd.label[click] == 1
        real = neg[neg >= 0]
        assert (sd.label[real] == 0).all() and (imp[real] == imp[click]).all()
        n_neg = int((sd.label[sd.offsets[imp[click]] : sd.offsets[imp[click] + 1]] == 0).sum())
        assert len(real) == min(4, n_neg)
        assert len(np.unique(real)) == len(real)  # distinct


def test_group_sampling_varies_between_epochs() -> None:
    sd = _split([[1] + [0] * 20])
    gi = rk.group_index(sd)
    a = rk.sample_groups(gi, 4, np.random.default_rng(0))
    b = rk.sample_groups(gi, 4, np.random.default_rng(1))
    assert not np.array_equal(a, b)


def test_candidate_rows_maps_impression_and_position() -> None:
    sd = _split([[0, 1], [1, 0, 0]], imp_ids=[50, 10])
    rows = rk.candidate_rows(sd, np.array([10, 50, 10]), np.array([2, 1, 0]))
    assert rows.tolist() == [4, 1, 2]
    with pytest.raises(ValueError):
        rk.candidate_rows(sd, np.array([99]), np.array([0]))
    with pytest.raises(ValueError):
        rk.candidate_rows(sd, np.array([50]), np.array([2]))


# ---------------------------------------------------------------- model
def _model(**kw: object) -> Ranker:
    torch.manual_seed(0)
    cfg = RankerConfig(n_dense=6, n_cat=4, n_sub=5, mlp=(32, 16), dropout=0.0, **kw)  # type: ignore[arg-type]
    return Ranker(cfg, TowerConfig(n_cat=4, n_sub=5, dropout=0.0))


def _inputs(b: int = 3, g: int = 4, length: int = 6) -> tuple[torch.Tensor, ...]:
    d = 128
    user = F.normalize(torch.randn(b, d), dim=-1)
    hist = F.normalize(torch.randn(b, length, d), dim=-1)
    mask = torch.ones(b, length, dtype=torch.bool)
    mask[1, 3:] = False
    mask[2] = False  # cold user
    cand = F.normalize(torch.randn(b, g, d), dim=-1)
    dense = torch.randn(b, g, 6)
    cat = torch.randint(0, 5, (b, g))
    sub = torch.randint(0, 6, (b, g))
    return user, hist, mask, cand, dense, cat, sub


def test_attention_weights_cover_only_real_history() -> None:
    model = _model().eval()
    user, hist, mask, *rest = _inputs()
    logits, w = model(user, hist, mask, *rest)
    assert logits.shape == (3, 4) and w.shape == (3, 4, 6)
    assert torch.allclose(w[0].sum(-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(w[1].sum(-1), torch.ones(4), atol=1e-5)
    assert (w[1, :, 3:] == 0).all()
    assert (w[2] == 0).all()  # no history: no weights, still a finite score
    assert torch.isfinite(logits).all()


def test_target_attention_depends_on_the_candidate_and_the_ablation_does_not() -> None:
    inputs = _inputs()
    _, w = _model().eval()(*inputs)
    assert not torch.allclose(w[0, 0], w[0, 1])
    _, w_mean = _model(attention=False).eval()(*inputs)
    assert torch.allclose(w_mean[0, 0], w_mean[0, 1])


@pytest.mark.parametrize("kw", [{"dcn": False}, {"dense": False}, {"attention": False}])
def test_ablations_run(kw: dict[str, bool]) -> None:
    logits, _ = _model(**kw).eval()(*_inputs())
    assert logits.shape == (3, 4) and torch.isfinite(logits).all()


def test_dense_features_change_the_score_unless_disabled() -> None:
    user, hist, mask, cand, dense, cat, sub = _inputs()
    for kw, changes in (({}, True), ({"dense": False}, False)):
        m = _model(**kw).eval()
        a, _ = m(user, hist, mask, cand, dense, cat, sub)
        b, _ = m(user, hist, mask, cand, dense + 1.0, cat, sub)
        assert (not torch.allclose(a, b)) == changes


def test_ranker_overfits_a_fixed_batch() -> None:
    model = _model()
    inputs = _inputs(b=8, g=5)
    valid = torch.ones(8, 5, dtype=torch.bool)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(150):
        logits, _ = model(*inputs)
        loss, _, _ = ranker_loss(logits, valid)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]


# ---------------------------------------------------------------- calibration
def test_platt_fixes_a_base_rate_shift_and_keeps_the_order() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 20_000)
    p_true = 1 / (1 + np.exp(-(1.2 * z - 3.0)))  # ~7% click rate
    y = (rng.random(len(z)) < p_true).astype(np.int64)
    raw = 1 / (1 + np.exp(-z))
    platt = fit_platt(z, y)
    assert platt.a == pytest.approx(1.2, abs=0.1) and platt.b == pytest.approx(-3.0, abs=0.15)
    assert ece(platt(z), y) < 0.01 < ece(raw, y)
    assert ece(fit_temperature(z, y)(z), y) > ece(platt(z), y)  # no intercept: cannot shift
    assert fit_best(z, y).kind == "platt"
    assert np.array_equal(np.argsort(platt(z)), np.argsort(z))


def test_calibration_report_cross_fits_by_user() -> None:
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(z - 2)))).astype(np.int64)
    users = rng.integers(0, 300, 5000)
    cal, rep = rk.calibration_report(z, y, users)
    assert rep["ece_calibrated"] < rep["ece_uncalibrated"]
    assert 0 <= rep["ece_cross_fitted"] < rep["ece_uncalibrated"]
    assert rep["calibrator"]["kind"] == cal.kind


# ---------------------------------------------------------------- mini-MIND
QUICK_TT = tt.TrainConfig(batch=128, epochs=2, patience=2, seed=0, threads=1)
QUICK = rk.RankerTrainConfig(batch=128, epochs=2, patience=2, seed=0, threads=1)


@pytest.fixture(scope="module")
def ready(
    processed: Path, topic_emb: np.ndarray, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, Path]:
    """Mini-MIND with category predictions, setting-S features and a trained two-tower."""
    category_clf.train_category_clf(processed, topic_emb, tmp_path_factory.mktemp("clf"), log=False)
    fd = features_dir(processed)
    if not ((fd / "train" / "_SUCCESS").exists() and (fd / "S" / "val" / "_SUCCESS").exists()):
        build_features(processed, "S", topic_emb)
    res = tt.train_two_tower(processed, topic_emb, QUICK_TT, full_eval=False, log=False)
    tt_dir = tmp_path_factory.mktemp("tt")
    tt.save_result(res, tt_dir)
    return processed, tt_dir


def test_dense_matrix_is_aligned_with_the_split(ready: tuple[Path, Path]) -> None:
    processed, _ = ready
    sd = rk.load_split(processed, "val")
    dense = rk.dense_matrix(processed, "S", "val", sd)
    names = rk.dense_names(processed)
    assert names[: len(STATE_FEATURE_NAMES)] == list(STATE_FEATURE_NAMES)
    assert dense.shape == (len(sd.cand), len(names)) and np.isfinite(dense).all()
    df = read_features(processed, "S", "val")
    rows = rk.candidate_rows(sd, df["imp_id"].to_numpy(), df["pos"].to_numpy())
    for j, name in enumerate(names):
        if name.endswith("_missing"):
            miss = np.isnan(df[name.removesuffix("_missing")].to_numpy())
            assert np.array_equal(np.asarray(dense[rows, j]) == 1, miss)
    j = names.index("art_title_len")  # never missing, no transform
    x = df["art_title_len"].to_numpy()
    z = np.asarray(dense[rows, j], dtype=np.float64)
    assert np.corrcoef(x, z)[0, 1] == pytest.approx(1.0, abs=1e-3)  # float16 storage


def test_dense_cache_is_reused_and_matches_a_fresh_build(ready: tuple[Path, Path]) -> None:
    processed, _ = ready
    sd = rk.load_split(processed, "val")
    first = rk.dense_matrix(processed, "S", "val", sd)
    cache = processed / "ranker_cache" / "dense_S_val.npy"
    stamp = cache.stat().st_mtime_ns
    again = rk.dense_matrix(processed, "S", "val", sd)
    assert cache.stat().st_mtime_ns == stamp  # read, not rewritten
    fresh = rk.dense_matrix(processed, "S", "val", sd, cache=False)
    assert np.array_equal(np.asarray(first), fresh) and np.array_equal(np.asarray(again), fresh)


def test_ranker_learns_on_mini_mind_quickly(
    ready: tuple[Path, Path], topic_emb: np.ndarray
) -> None:
    processed, tt_dir = ready
    t0 = time.perf_counter()
    res = rk.train_ranker(processed, topic_emb, tt_dir, QUICK, log=False)
    assert time.perf_counter() - t0 < 120
    assert np.isfinite(res.val_logits).all()
    assert res.val["ranking"]["auc"] > 0.6  # random is 0.5
    cal = res.val["calibration"]
    assert cal["ece_calibrated"] < cal["ece_uncalibrated"]
    assert 1 <= res.best_epoch <= QUICK.epochs


def test_ranker_ablations_run_on_mini_mind(ready: tuple[Path, Path], topic_emb: np.ndarray) -> None:
    processed, tt_dir = ready
    for kw in ({"freeze_towers": True}, {"dcn": False, "attention": False, "dense": False}):
        cfg = replace(QUICK, epochs=1, **kw)  # type: ignore[arg-type]
        res = rk.train_ranker(processed, topic_emb, tt_dir, cfg, log=False, max_steps=3)
        assert np.isfinite(res.val_logits).all()


def test_ranker_runs_are_deterministic(ready: tuple[Path, Path], topic_emb: np.ndarray) -> None:
    processed, tt_dir = ready
    cfg = replace(QUICK, epochs=1)
    a = rk.train_ranker(processed, topic_emb, tt_dir, cfg, log=False, max_steps=5)
    b = rk.train_ranker(processed, topic_emb, tt_dir, cfg, log=False, max_steps=5)
    assert np.array_equal(a.val_logits, b.val_logits)


def test_unknown_override_is_rejected() -> None:
    with pytest.raises(ValueError):
        tt.parse_overrides(["nope=1"], rk.RankerTrainConfig)
    assert tt.parse_overrides(["setting=O", "freeze_towers=true"], rk.RankerTrainConfig) == {
        "setting": "O",
        "freeze_towers": True,
    }


# ---------------------------------------------------------------- replay hooks (M6)
def _raw_table(processed: Path, split: str) -> tuple[SplitData, np.ndarray]:
    """Raw setting-S features of ``split`` in the split's flat candidate order."""
    sd = rk.load_split(processed, split)
    df = read_features(processed, "S", split)
    rows = rk.candidate_rows(sd, df["imp_id"].to_numpy(), df["pos"].to_numpy())
    raw = np.full((len(sd.cand), len(STATE_FEATURE_NAMES)), np.nan)
    raw[rows] = np.column_stack([df[n].to_numpy().astype(np.float64) for n in STATE_FEATURE_NAMES])
    return sd, raw


def test_feature_cands_hook_reorders_candidates(
    ready: tuple[Path, Path], topic_emb: np.ndarray
) -> None:
    from winnow_ml.features.build import load_world, replay

    processed, _ = ready
    sd, raw = _raw_table(processed, "val")
    got = np.full_like(raw, np.nan)

    def cands(s: str, j: int) -> np.ndarray | None:
        return (
            sd.cand[sd.offsets[j] : sd.offsets[j + 1]][::-1].astype(np.int64)
            if s == "val"
            else None
        )

    def sink(s: str, j: int, f: np.ndarray) -> None:
        got[sd.offsets[j] : sd.offsets[j + 1]] = f[::-1]

    replay(
        load_world(processed),
        "S",
        np.asarray(topic_emb, np.float32),
        sink,
        train=False,
        feature_cands=cands,
    )
    np.testing.assert_array_equal(np.isnan(got), np.isnan(raw))
    # tables store float32: the replay's float64 must round to exactly the stored values
    np.testing.assert_array_equal(np.nan_to_num(got.astype(np.float32)), np.nan_to_num(raw))


def test_variant_users_reproduce_cold_users(
    ready: tuple[Path, Path], topic_emb: np.ndarray
) -> None:
    from winnow_ml.eval.cold_start import cold_population
    from winnow_ml.features.build import load_world, replay

    processed, _ = ready
    sd, raw = _raw_table(processed, "val")
    cold = cold_population(processed, sd)
    assert cold.any()
    world = load_world(processed)
    offset = 1_000_000
    got = np.full_like(raw, np.nan)
    cold_users = set(sd.user_idx[cold].tolist())

    def variants(u: int) -> list[tuple[int, list[int], int]]:
        if u not in cold_users:
            return []
        items = world.hist_items.get(u)
        lst = [] if items is None else np.asarray(items).tolist()
        return [(offset + u, lst, int(world.hist_len.get(u, len(lst))))]

    def vsink(s: str, j: int, vid: int, f: np.ndarray) -> None:
        if s == "val":
            assert vid == offset + int(sd.user_idx[j])
            got[sd.offsets[j] : sd.offsets[j + 1]] = f

    replay(
        world,
        "S",
        np.asarray(topic_emb, np.float32),
        lambda *_: None,
        train=False,
        feature_cands=lambda s, j: None,
        variants=variants,
        variant_sink=vsink,
    )
    rows = np.repeat(cold, np.diff(sd.offsets))
    np.testing.assert_array_equal(np.isnan(got[rows]), np.isnan(raw[rows]))
    np.testing.assert_array_equal(
        np.nan_to_num(got[rows].astype(np.float32)), np.nan_to_num(raw[rows])
    )
