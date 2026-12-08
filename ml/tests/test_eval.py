"""Evaluation harness tests: slices, retrieval ranks, bootstrap, diversity, calibration, the
test-split lock, point-in-time popularity, and an end-to-end baseline run on the fixture."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.prepare import prepare
from winnow_ml.eval.calibration import ece, reliability
from winnow_ml.eval.data import load_split, seen_mask
from winnow_ml.eval.diversity import topk_diversity
from winnow_ml.eval.guard import LockedSplitError, head_tags, require_unlocked
from winnow_ml.eval.ranking import restrict
from winnow_ml.eval.retrieval import click_ranks
from winnow_ml.eval.stats import cluster_bootstrap, seed_summary
from winnow_ml.models.baselines import bpr_mf, popularity
from winnow_ml.models.baselines.base import EvalContext


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("eval") / "mini"
    prepare(get_dataset("mini"), out)
    return out


@pytest.fixture(scope="module")
def topic_emb(processed: Path) -> np.ndarray:
    """Category one-hot plus noise, unit length: a topical embedding without a real encoder."""
    news = pl.read_parquet(processed / "news.parquet", columns=["news_idx", "category"])
    cats = sorted(news["category"].unique().to_list())
    rng = np.random.default_rng(0)
    emb = np.zeros((int(news["news_idx"].max()) + 1, len(cats) + 4), dtype=np.float32)  # type: ignore[arg-type]
    for idx, cat in news.iter_rows():
        emb[idx, cats.index(cat)] = 1.0
        emb[idx, len(cats) :] = rng.normal(0, 0.3, 4)
    emb[1:] /= np.linalg.norm(emb[1:], axis=1, keepdims=True)
    return emb.astype(np.float16)


# ---------------------------------------------------------------- slices
def test_restrict_drops_degenerate_lists() -> None:
    labels = np.array([1, 0, 0, 1, 0], dtype=np.int8)
    scores = np.array([0.9, 0.1, 0.5, 0.2, 0.3])
    offsets = np.array([0, 3, 5])
    keep = np.array([True, False, True, True, False])  # imp 2 keeps only its click
    y, s, o = restrict(labels, scores, offsets, keep)
    assert y.tolist() == [1, 0] and s.tolist() == [0.9, 0.5] and o.tolist() == [0, 2]


def test_seen_mask(processed: Path) -> None:
    mask = seen_mask(processed)
    assert not mask[0], "padding row is never seen"
    assert 0 < mask.sum() < len(mask) - 1, "the fixture has articles unseen in train"
    assert seen_mask(processed, ("train", "val")).sum() >= mask.sum()


# ---------------------------------------------------------------- retrieval ranks
class _Static:
    def __init__(self, per_item: np.ndarray, personalized: bool) -> None:
        self.per_item = per_item
        self.personalized = personalized

    def score(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        row = self.per_item[items].astype(np.float32)
        return np.tile(row, (len(users), 1)) if self.personalized else row[None, :]


def test_click_ranks_with_ties() -> None:
    per_item = np.array([0, 5, 3, 3, 3, 1], dtype=np.float64)  # item 0 is padding
    items_set = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    tiebreak = np.array([0, 0, 2, 0, 1, 0])  # among items 2, 3, 4: 3 first, then 4, then 2
    users = np.array([7, 7, 9], dtype=np.int32)
    clicks = np.array([2, 3, 4], dtype=np.int32)
    for personalized in (False, True):
        ranks = click_ranks(_Static(per_item, personalized), users, clicks, items_set, tiebreak)
        assert ranks.tolist() == [3, 1, 2], personalized


def test_click_ranks_rejects_missing_item() -> None:
    with pytest.raises(ValueError):
        click_ranks(
            _Static(np.ones(4), False),
            np.array([0], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([1, 2], dtype=np.int32),
            np.arange(4),
        )


# ---------------------------------------------------------------- statistics
def test_bootstrap_constant_and_deterministic() -> None:
    users = np.repeat(np.arange(50), 3)
    ci = cluster_bootstrap({"c": np.full(150, 0.25)}, users, n_boot=200)["c"]
    assert ci.lo == ci.hi == ci.mean == 0.25
    rng = np.random.default_rng(1)
    v = {"x": rng.random(150)}
    a = cluster_bootstrap(v, users, n_boot=200, seed=3)["x"]
    b = cluster_bootstrap(v, users, n_boot=200, seed=3)["x"]
    assert a == b


def test_bootstrap_se_matches_theory_for_independent_users() -> None:
    rng = np.random.default_rng(0)
    v = rng.normal(0, 1, 4000)
    ci = cluster_bootstrap({"x": v}, np.arange(4000), n_boot=2000)["x"]
    assert ci.se == pytest.approx(v.std(ddof=1) / np.sqrt(4000), rel=0.1)
    assert ci.lo < v.mean() < ci.hi


def test_cluster_bootstrap_is_wider_for_correlated_impressions() -> None:
    rng = np.random.default_rng(0)
    user_effect = rng.normal(0, 1, 200)
    users = np.repeat(np.arange(200), 10)
    v = user_effect[users] + rng.normal(0, 0.1, len(users))
    clustered = cluster_bootstrap({"x": v}, users, n_boot=500)["x"]
    naive = cluster_bootstrap({"x": v}, np.arange(len(users)), n_boot=500)["x"]
    assert clustered.se > 2 * naive.se


def test_bootstrap_paired_difference_and_nans() -> None:
    users = np.repeat(np.arange(30), 2)
    a = np.linspace(0, 1, 60)
    ci = cluster_bootstrap({"d": a - a}, users, n_boot=100)["d"]
    assert ci.lo == ci.hi == 0.0
    v = a.copy()
    v[::2] = np.nan
    ci_nan = cluster_bootstrap({"v": v}, users, n_boot=100)["v"]
    assert ci_nan.mean == pytest.approx(np.nanmean(v))


def test_seed_summary() -> None:
    s = seed_summary([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == 1.0 and s["n_seeds"] == 3.0
    assert seed_summary([0.5])["std"] == 0.0


# ---------------------------------------------------------------- diversity / calibration
def test_topk_diversity_hand_case() -> None:
    emb = np.array([[0, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
    category = np.array([-1, 0, 0, 1])
    cand = np.array([1, 2, 1, 3], dtype=np.int32)
    scores = np.array([0.9, 0.8, 0.9, 0.8])
    offsets = np.array([0, 2, 4])  # imp 0: two identical vectors; imp 1: orthogonal
    d = topk_diversity(cand, scores, offsets, emb, category, k=10)
    assert d["ild@10"] == pytest.approx(0.5)  # mean of 0 and 1
    assert d["cat_coverage@10"] == pytest.approx(1.5)  # 1 and 2 categories
    top1 = topk_diversity(cand, scores, offsets, emb, category, k=1)
    assert np.isnan(top1["ild@1"]) and top1["cat_coverage@1"] == 1.0


def test_ece() -> None:
    assert ece(np.array([0.2, 0.2, 0.2, 0.2, 0.2]), np.array([1, 0, 0, 0, 0])) == pytest.approx(0.0)
    assert ece(np.array([0.9, 0.9]), np.array([0, 0])) == pytest.approx(0.9)
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    assert ece(p, (rng.random(len(p)) < p).astype(int)) < 0.01  # calibrated by construction
    r = reliability(np.array([0.0, 1.0]), np.array([0, 1]))
    assert r["count"].sum() == 2 and r["count"][-1] == 1, "p = 1 falls in the last bin"
    with pytest.raises(ValueError):
        ece(np.array([1.5]), np.array([1]))


# ---------------------------------------------------------------- the test-split lock
def test_guard() -> None:
    require_unlocked("val", tags=[])
    with pytest.raises(LockedSplitError):
        require_unlocked("test", tags=["v1", "prereg-1"])
    require_unlocked("test", tags=["offline-freeze-1"])
    assert isinstance(head_tags(), list)


def test_cli_refuses_test_split() -> None:
    from typer.testing import CliRunner

    from winnow_ml.cli import app

    if any(t.startswith("offline-freeze-") for t in head_tags()):
        pytest.skip("HEAD is a freeze commit")
    result = CliRunner().invoke(app, ["eval", "baselines", "-d", "mini", "--split", "test"])
    assert result.exit_code == 2


# ---------------------------------------------------------------- point-in-time popularity
def _brute_force_window(processed: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    ev = pl.read_parquet(
        processed / "events" / "*.parquet", columns=["news_idx", "time", "label"]
    ).with_columns(pl.col("time").dt.replace_time_zone(None))
    sd = load_split(processed, split)
    t_cand = np.repeat(sd.time, np.diff(sd.offsets))
    by_news = {k[0]: g for k, g in ev.group_by("news_idx")}
    clicks = np.zeros(len(sd.cand))
    shows = np.zeros(len(sd.cand))
    day = np.timedelta64(24, "h")
    for j, (item, t) in enumerate(zip(sd.cand, t_cand, strict=True)):
        g = by_news.get(int(item))
        if g is None:
            continue
        tt = g["time"].to_numpy()
        w = (tt >= t - day) & (tt < t)
        clicks[j] = g["label"].to_numpy()[w].sum()
        shows[j] = w.sum()
    return clicks, shows


def test_popularity_o_counts_match_brute_force(processed: Path) -> None:
    clicks, shows = popularity.windowed_counts(EvalContext(processed, "val"))
    ref_c, ref_s = _brute_force_window(processed, "val")
    np.testing.assert_array_equal(clicks, ref_c)
    np.testing.assert_array_equal(shows, ref_s)
    assert shows.sum() > 0


def test_popularity_o_never_reads_the_future(processed: Path, tmp_path: Path) -> None:
    """Flip every label at or after a cut-off time t0: scores of impressions at t <= t0 must
    not change."""
    copy = tmp_path / "mini"
    shutil.copytree(processed, copy)
    sd = load_split(processed, "val")
    t0 = sd.time[len(sd.time) // 2]
    for part in sorted((copy / "events").glob("*.parquet")):
        df = pl.read_parquet(part)
        late = df["time"].dt.replace_time_zone(None) >= t0.astype("datetime64[us]").item()
        df.with_columns(
            pl.when(pl.Series(late))
            .then(1 - pl.col("label"))
            .otherwise(pl.col("label"))
            .alias("label")
        ).write_parquet(part)
    before_c, before_s = popularity.windowed_counts(EvalContext(processed, "val"))
    after_c, after_s = popularity.windowed_counts(EvalContext(copy, "val"))
    early = np.repeat(sd.time <= t0, np.diff(sd.offsets))
    np.testing.assert_array_equal(before_c[early], after_c[early])
    np.testing.assert_array_equal(before_s[early], after_s[early])
    assert not np.array_equal(before_c[~early], after_c[~early]), "late scores do change"


# ---------------------------------------------------------------- BPR-MF
def test_bpr_cold_start_fallbacks(processed: Path) -> None:
    ctx = EvalContext(processed, "val")
    model, info = bpr_mf.fit(
        ctx, bpr_mf.BPRConfig(dim=8, max_epochs=2, batch=512), seed=0, log=False
    )
    assert info["n_impression_pairs"] > 0
    known = np.flatnonzero(model.known_item)[:3].astype(np.int32)
    unknown = np.flatnonzero(~model.known_item[1:])[:3].astype(np.int32) + 1
    user = np.int32(np.flatnonzero(model.known_user)[0])
    s_known = model.score_pairs(np.full(3, user), known)
    s_unknown = model.score_pairs(np.full(3, user), unknown)
    assert s_known.min() > s_unknown.max(), "unseen articles rank below every known one"
    model.known_user[user] = False
    items = np.concatenate([known, unknown])
    np.testing.assert_array_equal(
        model.score_pairs(np.full(6, user), items), model.popularity[items]
    )


def test_bpr_test_split_needs_fixed_epochs(processed: Path) -> None:
    with pytest.raises(ValueError):
        bpr_mf.fit(EvalContext(processed, "test"), bpr_mf.BPRConfig(dim=4), seed=0, log=False)


# ---------------------------------------------------------------- end to end
def test_run_baselines_end_to_end(processed: Path, topic_emb: np.ndarray, tmp_path: Path) -> None:
    from winnow_ml.eval.baselines import run_baselines

    out = run_baselines(
        "mini",
        "val",
        seeds=[0, 1],
        n_boot=100,
        processed=processed,
        emb=topic_emb,
        results_dir=tmp_path,
    )
    m = out["models"]
    assert set(m) == {"random", "popularity-s", "popularity-o", "content-cosine", "bpr-mf"}
    assert abs(m["random"]["summary"]["ranking/auc"]["mean"] - 0.5) < 0.05
    assert m["content-cosine"]["summary"]["ranking/auc"]["mean"] > 0.6
    assert m["random"]["summary"]["ranking/auc"]["n_seeds"] == 2
    best = [k for k, v in m.items() if v["is_best_setting_s"]]
    assert best == ["content-cosine"]
    assert "diff_vs_best" in m["random"] and "diff_vs_best" not in m["popularity-o"]
    assert m["random"]["diff_vs_best"]["ndcg@10"]["hi"] < 0
    rec = m["random"]["seeds"]["0"]["retrieval"]
    assert rec["pool/recall@100"] == pytest.approx(min(1.0, 100 / rec["pool/size"]), abs=0.08)
    assert "retrieval" not in m["popularity-o"]["seeds"]["0"]
    assert 0 <= m["popularity-o"]["seeds"]["0"]["calibration"]["ece"] < 0.2
    saved = json.loads((tmp_path / "metrics" / "baselines_mini_val.json").read_text())
    assert saved["n_impressions"] == out["n_impressions"]
    assert (tmp_path / "figures" / "calibration_mini_val_popularity-o.png").exists()
    assert (processed / "eval" / "val" / "bpr-mf.npz").exists()

    # the report renders the same file as if it were a real dataset
    from winnow_ml.report import render

    root = tmp_path / "root"
    (root / "results" / "metrics").mkdir(parents=True)
    (root / "results" / "metrics" / "baselines_mind-small_val.json").write_text(
        json.dumps({**saved, "dataset": "mind-small"})
    )
    md = render(root)
    for label in ("random", "popularity-S", "popularity-O", "content-cosine", "BPR-MF"):
        assert f"| {label}" in md
    assert "Setting O" in md and "Recall@K" in md and "best |" in md


def test_model_config_uses_chosen_values_outside_val() -> None:
    from winnow_ml.eval.baselines import model_config

    cfg = {
        "popularity_o": {"kappa_grid": [0.1, 1.0]},
        "bpr_mf": {"dim": 8},
        "chosen": {"mind-small": {"kappa": 1.0, "bpr_epochs": 2}},
    }
    val = model_config(cfg, "mind-small", "val")
    assert "kappa" not in val["popularity_o"] and "epochs" not in val["bpr_mf"]
    test = model_config(cfg, "mind-small", "test")
    assert test["popularity_o"]["kappa"] == 1.0 and test["bpr_mf"]["epochs"] == 2
    missing = model_config(cfg, "mind-large", "test")
    assert missing["popularity_o"]["kappa"] is None and missing["bpr_mf"]["epochs"] is None
    assert cfg["bpr_mf"] == {"dim": 8}  # not mutated
