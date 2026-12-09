"""Feature functions and the in-memory store: bucketing, smoothing, percentiles, window sums,
decayed affinities, and the equivalence of batched and per-event updates."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from winnow_core.features.compute import (
    COLUMN,
    Event,
    apply_event,
    apply_impression,
    beta_ctr,
    impression_features,
    percentile_in,
    pool_snapshot,
    seed_user,
)
from winnow_core.features.inmemory import InMemoryStateStore
from winnow_core.features.spec import (
    A_VIEW,
    BUCKET_SECONDS,
    DEFAULT_CTR,
    FEATURES,
    HALF_LIFE_SECONDS,
    HIST_MAX,
    KAPPA_ARTICLE,
    KIND_CLICK,
    KIND_SEED,
    RETAIN_BUCKETS,
    STATE_FEATURE_NAMES,
    SUB_OFFSET,
    TOTAL,
    bucket_of,
    feature_spec_json,
)

T0 = 1_573_257_600.0  # 2019-11-09 00:00 UTC, a bucket boundary


def _store(n_articles: int = 6) -> InMemoryStateStore:
    s = InMemoryStateStore()
    aids = list(range(1, n_articles + 1))
    s.put_articles(
        aids,
        [a % 3 for a in aids],
        [a % 2 for a in aids],
        [T0 - 3600.0] * n_articles,
        [5.0] * n_articles,
    )
    return s


def _emb(n: int = 7, d: int = 4, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ---------------------------------------------------------------- spec and helpers
def test_spec_names_are_unique_and_ordered() -> None:
    names = [f.name for f in FEATURES]
    assert len(names) == len(set(names))
    assert list(STATE_FEATURE_NAMES) == [f.name for f in FEATURES if f.source == "state"]
    assert feature_spec_json()["constants"]["bucket_seconds"] == BUCKET_SECONDS


def test_bucket_boundaries() -> None:
    assert bucket_of(T0) == bucket_of(T0 + BUCKET_SECONDS - 0.001)
    assert bucket_of(T0 + BUCKET_SECONDS) == bucket_of(T0) + 1
    assert bucket_of(-1.0) == -1


def test_beta_ctr_and_percentile() -> None:
    ctr = beta_ctr(np.array([0, 3]), np.array([0, 10]), np.array([0.05, 0.05]), 2.0)
    assert ctr == pytest.approx([0.05, (3 + 0.1) / 12])
    pool = np.array([0, 0, 1, 5])
    assert percentile_in(pool, np.array([0, 1, 7, 3])) == pytest.approx([0.25, 0.625, 1.0, 0.75])
    assert np.isnan(percentile_in(np.zeros(0, dtype=np.int64), np.array([1]))).all()


# ---------------------------------------------------------------- counters
@given(
    st.lists(st.tuples(st.integers(0, 700), st.integers(1, 5)), min_size=1, max_size=60),
    st.integers(0, 40),
    st.lists(st.integers(1, 300), min_size=1, max_size=4),
)
@settings(max_examples=200, deadline=None)
def test_window_counts_match_brute_force(
    incs: list[tuple[int, int]], ahead: int, lengths: list[int]
) -> None:
    s = InMemoryStateStore()
    for b, n in incs:  # arbitrary order: out-of-order increments are allowed
        s.incr("x", ["k"], [n], b)
    newest = max(b for b, _ in incs)
    last = newest + ahead
    got = s.window_counts("x", ["k", "missing"], last, lengths)
    for j, n in enumerate(lengths):
        if last - n < newest - RETAIN_BUCKETS:
            continue  # older than any real query; folded away
        want = sum(c for b, c in incs if last - n < b <= last)
        assert got[0, j] == want
        assert got[1, j] == 0


def test_prune_keeps_every_visible_count() -> None:
    s = InMemoryStateStore()
    for b in range(0, 1000, 7):
        s.incr("x", ["old", "live"], [1, 2], b)
    s.incr("x", ["live"], [5], 2000)
    before = s.window_counts("x", ["live"], 2000, (288,))
    s.prune(2000 - RETAIN_BUCKETS)
    assert s.active_keys("x", 0) == ["live"]
    assert (s.window_counts("x", ["live", "old"], 2000, (288,)) == [[before[0, 0]], [0]]).all()


# ---------------------------------------------------------------- user state
def test_affinity_decays_with_half_life() -> None:
    s = _store()
    week = HALF_LIFE_SECONDS
    for aid, dt in ((3, 0.0), (6, 0.0), (1, week)):  # cats: 3%3=0, 6%3=0, 1%3=1
        apply_event(s, Event("click", "u", aid, T0 + dt))
    st_ = s.get_user("u")
    assert st_ is not None
    assert st_.aff[0] == pytest.approx(1.0)  # 2 clicks, one half-life ago
    assert st_.aff[1] == pytest.approx(1.0)
    assert st_.aff[TOTAL] == pytest.approx(2.0)
    feats = impression_features(s, "u", np.array([3, 1, 2]), T0 + week, _emb())
    assert feats[:, COLUMN["user_aff_cat"]] == pytest.approx([0.5, 0.5, 0.0])
    # top category: cat 0 and 1 tie at 1.0 -> the smaller code wins
    assert feats[:, COLUMN["pair_top_cat"]].tolist() == [1.0, 0.0, 0.0]


def test_seed_equals_clicks_at_one_timestamp() -> None:
    items = [1, 2, 2, 5, 4]
    a, b = _store(), _store()
    assert seed_user(a, "u", items, T0, KIND_SEED, n_clicks=80)
    assert not seed_user(a, "u", [1], T0, KIND_SEED)  # already known: unchanged
    for aid in items:
        apply_event(b, Event("click", "u", aid, T0))
    ua, ub = a.get_user("u"), b.get_user("u")
    assert ua is not None and ub is not None
    assert ua.aff == ub.aff and ua.aff_ts == ub.aff_ts
    assert list(ua.hist_items) == list(ub.hist_items)
    assert list(ua.hist_kind) == [KIND_SEED] * 5 and list(ub.hist_kind) == [KIND_CLICK] * 5
    assert ua.n_clicks == 80 and ub.n_clicks == 5


def test_history_keeps_newest_and_session_ignores_seed() -> None:
    s = _store()
    seed_user(s, "u", [1] * (HIST_MAX + 5), T0, KIND_SEED)
    apply_event(s, Event("click", "u", 2, T0 + 60))
    u = s.get_user("u")
    assert u is not None and len(u.hist_items) == HIST_MAX and u.hist_items[-1] == 2
    f = impression_features(s, "u", np.array([3]), T0 + 120, _emb())
    assert f[0, COLUMN["user_sess_clicks_30m"]] == 1.0  # the seed clicks at T0 do not count
    assert f[0, COLUMN["user_hist_len"]] == HIST_MAX + 6
    late = impression_features(s, "u", np.array([3]), T0 + 60 + 1800, _emb())
    assert late[0, COLUMN["user_sess_clicks_30m"]] == 0.0


# ---------------------------------------------------------------- batched updates
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["u1", "u2"]),
            st.lists(st.integers(1, 8), min_size=1, max_size=6, unique=True),
            st.lists(st.booleans(), min_size=6, max_size=6),
            st.integers(0, 400),
        ),
        min_size=1,
        max_size=12,
    )
)
@settings(max_examples=80, deadline=None)
def test_apply_impression_equals_events(
    imps: list[tuple[str, list[int], list[bool], int]],
) -> None:
    a, b = _store(8), _store(8)
    a.put_articles([8], [-1], [-1], [float("nan")], [float("nan")])  # one unknown category
    b.put_articles([8], [-1], [-1], [float("nan")], [float("nan")])
    t = T0
    for user, aids, clicks, dt in imps:
        t += dt
        clicked = np.array(clicks[: len(aids)])
        apply_impression(a, user, np.array(aids), clicked, t)
        for aid in aids:
            apply_event(b, Event("view", user, aid, t))
        for aid, c in zip(aids, clicked, strict=True):
            if c:
                apply_event(b, Event("click", user, aid, t))
    emb = _emb(10)
    now = t + 1
    cands = np.arange(1, 10)  # includes 9, which the store has never heard of
    for user in ("u1", "u2", "nobody"):
        fa = impression_features(a, user, cands, now, emb)
        fb = impression_features(b, user, cands, now, emb)
        assert np.array_equal(fa, fb, equal_nan=True)


def test_features_of_unknown_user_and_article() -> None:
    s = _store()
    f = impression_features(s, "new", np.array([1, 99]), T0, _emb(100))
    assert f[:, COLUMN["user_hist_len"]].tolist() == [0.0, 0.0]
    assert np.isnan(f[:, COLUMN["pair_hist_cos_max"]]).all()
    assert np.isnan(f[:, COLUMN["user_aff_cat"]]).all()
    assert f[0, COLUMN["art_ctr_24h"]] == pytest.approx(DEFAULT_CTR)  # no data: the prior
    assert f[0, COLUMN["art_age_hours"]] == pytest.approx(1.0)
    assert np.isnan(f[1, COLUMN["art_age_hours"]])  # unknown article
    assert np.isnan(f[:, COLUMN["art_pop_pct_24h"]]).all()  # empty pool


def test_ctr_windows_and_pool_snapshot() -> None:
    s = _store()
    # article 1: 10 views, 4 clicks two hours ago; article 2: 5 views now-ish, no click
    for i in range(10):
        apply_impression(s, f"v{i}", np.array([1]), np.array([i < 4]), T0)
    for i in range(5):
        apply_impression(s, f"w{i}", np.array([2]), np.array([False]), T0 + 7200)
    now = T0 + 7200 + 60  # same bucket as the article-2 views
    f = impression_features(s, "x", np.array([1, 2]), now, _emb())
    # article 1 had nothing in the last hour, 4/10 in 6 h
    m1 = f[0, COLUMN["art_ctr_1h"]]
    assert f[0, COLUMN["art_ctr_6h"]] > m1
    assert f[0, COLUMN["art_ctr_6h"]] == pytest.approx(
        (4 + KAPPA_ARTICLE * m1) / (10 + KAPPA_ARTICLE)
    )
    # pool snapshot ignores the current bucket: only article 1 is in the pool
    pool = pool_snapshot(s, bucket_of(now))
    assert pool.tolist() == [4]
    assert f[:, COLUMN["art_pop_pct_24h"]].tolist() == [0.5, 0.0]
    assert s.active_keys(A_VIEW, bucket_of(now) - 288) != []


def test_fatigue_counts_unclicked_views_of_the_category() -> None:
    s = _store()
    apply_impression(s, "u", np.array([1, 4, 2]), np.array([True, False, False]), T0)  # cats 1,1,2
    f = impression_features(s, "u", np.array([4, 2, 3]), T0 + 60, _emb())
    assert f[:, COLUMN["user_fatigue_cat_24h"]].tolist() == [1.0, 1.0, 0.0]
    later = impression_features(s, "u", np.array([4]), T0 + 86400 + 600, _emb())
    assert later[0, COLUMN["user_fatigue_cat_24h"]] == 0.0


def test_subcategory_affinity_keys() -> None:
    s = _store()
    apply_event(s, Event("click", "u", 3, T0))  # cat 0, sub 1
    u = s.get_user("u")
    assert u is not None and set(u.aff) == {0, SUB_OFFSET + 1, TOTAL}


def test_unknown_event_type() -> None:
    with pytest.raises(ValueError, match="unknown event type"):
        apply_event(_store(), Event("share", "u", 1, T0))
