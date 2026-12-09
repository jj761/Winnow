"""Point-in-time feature builder and category classifier: leakage property, in-memory vs Redis
parity, setting S freezing, normalization from train only, and cross-fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from winnow_core.features.inmemory import InMemoryStateStore
from winnow_core.features.redis_store import RedisStateStore
from winnow_core.features.spec import A_VIEW, RETAIN_BUCKETS, STATE_FEATURE_NAMES
from winnow_ml.eval.data import load_split
from winnow_ml.features.build import (
    DenseInts,
    Impressions,
    PackedLists,
    World,
    build_features,
    features_dir,
    norm_stats,
    read_features,
    replay,
)
from winnow_ml.models import category_clf

T0 = 1_573_257_600.0  # 2019-11-09 00:00 UTC
DAY = 86400.0
N_ART = 10
N_USERS = 4


# ---------------------------------------------------------------- random worlds
@st.composite
def worlds(draw: st.DrawFn) -> World:
    """A few articles and users; impressions over three days, one day per split, with many
    shared timestamps and buckets."""
    aids = np.arange(1, N_ART + 1, dtype=np.int64)
    cat = np.array(draw(st.lists(st.integers(-1, 2), min_size=N_ART, max_size=N_ART)))
    sub = np.array(draw(st.lists(st.integers(-1, 3), min_size=N_ART, max_size=N_ART)))
    hist_items: dict[int, np.ndarray] = {}
    hist_len: dict[int, int] = {}
    for u in range(N_USERS):
        h = draw(st.lists(st.integers(1, N_ART), max_size=4))
        if h:
            hist_items[u] = np.array(h, dtype=np.int64)
            hist_len[u] = len(h) + draw(st.integers(0, 3))
    splits: dict[str, Impressions] = {}
    imp_id = 0
    for day, split in enumerate(("train", "val", "test")):
        n = draw(st.integers(1, 8))
        # seconds into the day; few distinct values so timestamps and buckets repeat
        secs = sorted(
            draw(
                st.lists(
                    st.sampled_from([0, 30, 299, 300, 3700, 40000, 86399]), min_size=n, max_size=n
                )
            )
        )
        users, offsets, cand, label = [], [0], [], []
        for _ in range(n):
            c = draw(st.lists(st.integers(1, N_ART), min_size=1, max_size=5, unique=True))
            lab = draw(st.lists(st.integers(0, 1), min_size=len(c), max_size=len(c)))
            users.append(draw(st.integers(0, N_USERS - 1)))
            cand += c
            label += lab
            offsets.append(len(cand))
        splits[split] = Impressions(
            imp_id=np.arange(imp_id, imp_id + n, dtype=np.int64),
            user=np.array(users, dtype=np.int64),
            time_s=T0 + day * DAY + np.array(secs, dtype=np.float64),
            offsets=np.array(offsets, dtype=np.int64),
            cand=np.array(cand, dtype=np.int64),
            label=np.array(label, dtype=np.int8),
        )
        imp_id += n
    return World(
        aids=aids,
        cat=cat,
        sub=sub,
        first_seen=T0
        + np.array(
            draw(st.lists(st.sampled_from([-DAY, 0.0, 1000.0]), min_size=N_ART, max_size=N_ART))
        ),
        title_len=np.full(N_ART, 7.0),
        hist_items=hist_items,
        hist_len=hist_len,
        period_start=T0,
        splits=splits,
    )


def _emb() -> np.ndarray:
    x = np.random.default_rng(1).normal(size=(N_ART + 1, 5)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _run(
    world: World, setting: str, store: object | None = None
) -> dict[tuple[str, int], np.ndarray]:
    out: dict[tuple[str, int], np.ndarray] = {}

    def sink(split: str, j: int, feats: np.ndarray) -> None:
        out[(split, j)] = feats

    replay(world, setting, _emb(), sink, store=store)  # type: ignore[arg-type]
    return out


def _perturb_from(world: World, cut: float, seed: int) -> World:
    """Flip labels of every impression at or after ``cut`` and add a late impression."""
    rng = np.random.default_rng(seed)
    splits = {}
    for name, imps in world.splits.items():
        label = imps.label.copy()
        late = np.repeat(imps.time_s >= cut, np.diff(imps.offsets))
        label[late] = rng.integers(0, 2, late.sum())
        splits[name] = Impressions(
            imps.imp_id, imps.user, imps.time_s, imps.offsets, imps.cand, label
        )
    t = splits["test"]
    splits["test"] = Impressions(
        np.r_[t.imp_id, t.imp_id[-1] + 1],
        np.r_[t.user, 0],
        np.r_[t.time_s, t.time_s[-1] + 1.0],
        np.r_[t.offsets, t.offsets[-1] + 3],
        np.r_[t.cand, [1, 2, 3]],
        np.r_[t.label, np.ones(3, dtype=np.int8)],
    )
    return World(**{**world.__dict__, "splits": splits})


# ---------------------------------------------------------------- leakage
@given(worlds(), st.integers(0, 2), st.floats(0, 1), st.integers(0, 1000))
@settings(max_examples=150, deadline=None)
def test_events_at_or_after_t_never_change_features_at_t(
    world: World, cut_day: int, frac: float, seed: int
) -> None:
    times = world.splits[("train", "val", "test")[cut_day]].time_s
    cut = float(times[min(int(frac * len(times)), len(times) - 1)])
    other = _perturb_from(world, cut, seed)
    for setting in ("S", "O"):
        a, b = _run(world, setting), _run(other, setting)
        for (split, j), feats in a.items():
            if world.splits[split].time_s[j] <= cut:
                assert np.array_equal(feats, b[(split, j)], equal_nan=True), (setting, split, j)


@given(worlds(), st.integers(0, 1000))
@settings(max_examples=60, deadline=None)
def test_setting_s_never_reads_the_evaluated_period(world: World, seed: int) -> None:
    """In S, val features ignore every val and test label, and test ignores test labels."""
    flipped_val = _perturb_from(world, world.splits["val"].time_s[0], seed)
    a, b = _run(world, "S"), _run(flipped_val, "S")
    for (split, j), feats in a.items():
        if split == "val":
            assert np.array_equal(feats, b[(split, j)], equal_nan=True)
    flipped_test = _perturb_from(world, world.splits["test"].time_s[0], seed)
    c = _run(flipped_test, "S")
    for (split, j), feats in a.items():
        if split == "test":
            assert np.array_equal(feats, c[(split, j)], equal_nan=True)


@given(worlds())
@settings(max_examples=40, deadline=None)
def test_train_features_are_the_same_in_both_settings(world: World) -> None:
    a, b = _run(world, "S"), _run(world, "O")
    for key, feats in a.items():
        if key[0] == "train":
            assert np.array_equal(feats, b[key], equal_nan=True)


# ---------------------------------------------------------------- parity
@pytest.mark.redis
@given(worlds())
@settings(max_examples=25, deadline=None)
def test_redis_and_in_memory_give_identical_features(redis_url: str, world: World) -> None:
    store = RedisStateStore.from_url(redis_url)
    store.r.flushdb()
    a = _run(world, "O")
    b = _run(world, "O", store=store)
    assert a.keys() == b.keys()
    for key, feats in a.items():
        assert np.array_equal(feats, b[key], equal_nan=True), key


@pytest.mark.redis
def test_redis_prune_matches_in_memory(redis_url: str) -> None:
    redis_store = RedisStateStore.from_url(redis_url)
    redis_store.r.flushdb()
    stores = (InMemoryStateStore(), redis_store)
    for s in stores:
        for b in range(0, 1000, 7):
            s.incr(A_VIEW, [1, 2], [1, 2], b)
        s.incr(A_VIEW, [2], [5], 2000)
        s.prune(2000 - RETAIN_BUCKETS)
    mem, red = stores
    assert red.active_keys(A_VIEW, 0) == mem.active_keys(A_VIEW, 0) == [2]
    assert not redis_store.r.exists(f"cnt:{A_VIEW}:1")
    lengths = (12, 288)
    assert np.array_equal(
        red.window_counts(A_VIEW, [1, 2], 2000, lengths),
        mem.window_counts(A_VIEW, [1, 2], 2000, lengths),
    )
    redis_store.r.flushdb()


@given(st.dictionaries(st.integers(0, 50), st.lists(st.integers(0, 2**31 - 1), max_size=6)))
def test_packed_lists_behave_like_a_dict(d: dict[int, list[int]]) -> None:
    keys = np.array(sorted(d), dtype=np.int64)
    lens = np.array([len(d[k]) for k in keys], dtype=np.int64)
    flat = np.array([x for k in keys for x in d[k]], dtype=np.int32)
    packed = PackedLists(keys, np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), flat)
    assert len(packed) == len(d)
    assert list(packed) == sorted(d)
    for k in range(-1, 53):
        assert (k in packed) == (k in d)
        got = packed.get(k)
        if k in d:
            assert got is not None
            assert got.tolist() == d[k]
        else:
            assert got is None
    dense = DenseInts(keys, lens)
    assert dict(dense) == {k: len(v) for k, v in d.items()}


# ---------------------------------------------------------------- classifier
def test_make_tasks_rare_classes() -> None:
    news = pl.DataFrame(
        {
            "category": ["a"] * 30 + ["b"] * 25 + ["rare"] * 2,
            "subcategory": ["x"] * 40 + ["y"] * 15 + ["z"] * 2,
        }
    )
    cat, sub = category_clf.make_tasks(news)
    assert cat.classes == ("a", "b")
    assert cat.trainable.sum() == 55
    assert sub.classes == ("other", "x")  # y has fewer than MIN_CLASS articles
    assert set(sub.labels[40:55]) == {"other"}


def test_cross_fitting_never_predicts_an_article_with_its_own_label(
    processed: Path, topic_emb: np.ndarray
) -> None:
    news = pl.read_parquet(
        processed / "news.parquet", columns=["news_idx", "category", "subcategory"]
    )
    x = np.asarray(topic_emb[news["news_idx"].to_numpy()], dtype=np.float32)
    cat, _ = category_clf.make_tasks(news)
    fold = category_clf.fold_ids(len(x), seed=0)
    code, conf, trained_on = category_clf.cross_fit(x, cat, fold, c=1.0)
    for k, rows in enumerate(trained_on):
        assert not np.any(fold[rows] == k)  # fold k's model never saw fold k
        held = np.flatnonzero(fold == k)
        refit = category_clf._fit(x[rows], cat.labels[rows], 1.0)  # pyright: ignore[reportPrivateUsage]
        assert (np.asarray(cat.classes)[code[held]] == refit.predict(x[held])).all()
    assert (conf > 0).all() and (code >= 0).all()
    assert (np.asarray(cat.classes)[code] == cat.labels).mean() > 0.9  # topical embedding


# ---------------------------------------------------------------- the real builder
def test_build_features_on_fixture(processed: Path, topic_emb: np.ndarray, tmp_path: Path) -> None:
    category_clf.train_category_clf(processed, topic_emb, tmp_path / "clf", log=False)
    # O with skip_train runs first (as it would in parallel with S) and leaves train alone
    o = build_features(processed, "O", topic_emb, skip_train=True)
    assert not o["train_built"]
    assert not (features_dir(processed) / "train").exists()
    s = build_features(processed, "S", topic_emb)
    assert s["train_built"]
    with pytest.raises(ValueError, match="exclusive"):
        build_features(processed, "O", topic_emb, rebuild_train=True, skip_train=True)
    for split in ("train", "val", "test"):
        sd = load_split(processed, split)
        for setting in ("S", "O"):
            df = read_features(processed, setting, split)
            assert df.height == len(sd.cand)
            assert (
                df["imp_id"].to_numpy().tolist()
                == np.repeat(sd.imp_id, np.diff(sd.offsets)).tolist()
            )
            assert df.columns[2:] == list(STATE_FEATURE_NAMES)
    # S and O agree on the first val timestamp (same state), and differ later on
    sv, ov = read_features(processed, "S", "val"), read_features(processed, "O", "val")
    assert not sv.equals(ov)
    # normalization statistics come from train only
    stats = norm_stats(features_dir(processed) / "train")
    for part in (features_dir(processed) / "O" / "val").glob("part-*.parquet"):
        pl.read_parquet(part).with_columns(pl.col(STATE_FEATURE_NAMES[0]) * 1000).write_parquet(
            part
        )
    assert norm_stats(features_dir(processed) / "train") == stats
    assert stats["user_hist_len"]["transform"] == "log1p"
    assert 0 <= float(stats["art_ctr_24h"]["mean"]) <= 1
