"""Pure feature functions shared by the offline builder and the online services.

Everything goes through a ``StateStore``; the same calls on the same event sequence give
bit-identical features with either backend.

* ``apply_event`` / ``apply_impression``: update state with views, clicks and "not interested".
* ``seed_user``: load clicks from before the logged period (MIND's History field) or onboarding
  pseudo-history, exactly as if they had been clicked at one timestamp.
* ``impression_features``: every state feature of ``spec.STATE_FEATURES`` for one user and a
  batch of candidates, as of time ``now``. It reads state only; the caller makes sure events at
  or after ``now`` have not been applied.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from winnow_core.features.spec import (
    A_CLICK,
    A_VIEW,
    C_CLICK,
    C_VIEW,
    DEFAULT_CTR,
    HALF_LIFE_SECONDS,
    HIST_MAX,
    KAPPA_ARTICLE,
    KAPPA_CATEGORY,
    KIND_CLICK,
    KIND_PSEUDO,
    SESSION_SECONDS,
    STATE_FEATURE_NAMES,
    SUB_OFFSET,
    TOTAL,
    UC_CLICK,
    UC_NI,
    UC_VIEW,
    WINDOWS,
    bucket_of,
)
from winnow_core.features.state import Key, StateStore, UserState

EVENT_TYPES = ("view", "click", "not_interested")
COLUMN = {name: i for i, name in enumerate(STATE_FEATURE_NAMES)}
_LENGTHS = (WINDOWS["1h"], WINDOWS["6h"], WINDOWS["24h"])
_DAY = WINDOWS["24h"]


@dataclass(frozen=True)
class Event:
    type: str  # one of EVENT_TYPES
    user: Key
    article: int
    ts: float


# ---------------------------------------------------------------------- smoothing helpers
def beta_ctr(
    clicks: NDArray[np.int64], views: NDArray[np.int64], prior: NDArray[np.float64], kappa: float
) -> NDArray[np.float64]:
    """Beta-smoothed CTR ``(c + kappa * prior) / (v + kappa)``."""
    return (clicks + kappa * prior) / (views + kappa)


def percentile_in(pool_sorted: NDArray[np.int64], values: NDArray[np.int64]) -> NDArray[np.float64]:
    """Mid-rank percentile of each value within a sorted pool: ``(below + equal / 2) / n``.
    NaN when the pool is empty."""
    n = len(pool_sorted)
    if n == 0:
        return np.full(len(values), np.nan)
    lo = np.searchsorted(pool_sorted, values, side="left")
    hi = np.searchsorted(pool_sorted, values, side="right")
    return (lo + 0.5 * (hi - lo)) / n


def decay_factor(dt: float) -> float:
    return 2.0 ** (-dt / HALF_LIFE_SECONDS)


# ---------------------------------------------------------------------- user state updates
def _add_click(state: UserState, aid: int, cat: int, sub: int, ts: float, kind: int) -> None:
    if state.aff_ts is not None and ts != state.aff_ts:
        f = decay_factor(ts - state.aff_ts)
        for k in state.aff:
            state.aff[k] *= f
    state.aff_ts = ts
    aff = state.aff
    if cat >= 0:
        aff[cat] = aff.get(cat, 0.0) + 1.0
    if sub >= 0:
        aff[SUB_OFFSET + sub] = aff.get(SUB_OFFSET + sub, 0.0) + 1.0
    aff[TOTAL] = aff.get(TOTAL, 0.0) + 1.0
    state.hist_items.append(aid)
    state.hist_ts.append(ts)
    state.hist_kind.append(kind)
    if len(state.hist_items) > HIST_MAX:
        del state.hist_items[0]
        del state.hist_ts[0]
        del state.hist_kind[0]
    if kind != KIND_PSEUDO:
        state.n_clicks += 1


def seed_user(
    store: StateStore,
    uid: Key,
    items: Sequence[int],
    ts: float,
    kind: int,
    n_clicks: int | None = None,
) -> bool:
    """Initialize an unknown user from clicks at one timestamp (oldest first). ``n_clicks``
    overrides the click count when only the newest items are kept (MIND stores 50).
    Returns False, changing nothing, if the user already has state."""
    if store.get_user(uid) is not None:
        return False
    state = UserState(pseudo=kind == KIND_PSEUDO)
    if len(items):
        meta = store.get_articles(np.asarray(items, dtype=np.int64))
        for aid, cat, sub in zip(items, meta.cat.tolist(), meta.sub.tolist(), strict=True):
            _add_click(state, int(aid), cat, sub, ts, kind)
    if n_clicks is not None and kind != KIND_PSEUDO:
        state.n_clicks = n_clicks
    store.put_user(uid, state)
    return True


def _category_counts(uid: Key, cats: NDArray[np.int64]) -> tuple[list[int], list[Key], list[int]]:
    vals, counts = np.unique(cats[cats >= 0], return_counts=True)
    keys = [int(c) for c in vals]
    return keys, [(uid, c) for c in keys], [int(n) for n in counts]


def apply_impression(
    store: StateStore,
    uid: Key,
    aids: NDArray[np.int64],
    clicked: NDArray[np.bool_],
    ts: float,
) -> None:
    """Views of every candidate, then clicks in candidate order. Equal to calling
    ``apply_event`` for each view and then each click."""
    aids = np.asarray(aids, dtype=np.int64)
    clicked = np.asarray(clicked, dtype=np.bool_)
    b = bucket_of(ts)
    meta = store.get_articles(aids)
    store.incr(A_VIEW, aids.tolist(), [1] * len(aids), b)
    cats, ukeys, counts = _category_counts(uid, meta.cat)
    if cats:
        store.incr(C_VIEW, cats, counts, b)
        store.incr(UC_VIEW, ukeys, counts, b)
    if not clicked.any():
        return
    c_aids = aids[clicked]
    store.incr(A_CLICK, c_aids.tolist(), [1] * len(c_aids), b)
    cats, ukeys, counts = _category_counts(uid, meta.cat[clicked])
    if cats:
        store.incr(C_CLICK, cats, counts, b)
        store.incr(UC_CLICK, ukeys, counts, b)
    state = store.get_user(uid) or UserState()
    for aid, cat, sub in zip(
        c_aids.tolist(), meta.cat[clicked].tolist(), meta.sub[clicked].tolist(), strict=True
    ):
        _add_click(state, aid, cat, sub, ts, KIND_CLICK)
    store.put_user(uid, state)


def apply_event(store: StateStore, ev: Event) -> None:
    b = bucket_of(ev.ts)
    meta = store.get_articles(np.array([ev.article], dtype=np.int64))
    cat, sub = int(meta.cat[0]), int(meta.sub[0])
    if ev.type == "view":
        store.incr(A_VIEW, [ev.article], [1], b)
        if cat >= 0:
            store.incr(C_VIEW, [cat], [1], b)
            store.incr(UC_VIEW, [(ev.user, cat)], [1], b)
    elif ev.type == "click":
        store.incr(A_CLICK, [ev.article], [1], b)
        if cat >= 0:
            store.incr(C_CLICK, [cat], [1], b)
            store.incr(UC_CLICK, [(ev.user, cat)], [1], b)
        state = store.get_user(ev.user) or UserState()
        _add_click(state, ev.article, cat, sub, ev.ts, KIND_CLICK)
        store.put_user(ev.user, state)
    elif ev.type == "not_interested":
        if cat >= 0:
            store.incr(UC_NI, [(ev.user, cat)], [1], b)
    else:
        raise ValueError(f"unknown event type {ev.type!r}; expected one of {EVENT_TYPES}")


# ---------------------------------------------------------------------- features
def pool_snapshot(store: StateStore, bucket: int) -> NDArray[np.int64]:
    """Sorted 24 h click counts of the pool: articles viewed in the 24 h before ``bucket``
    (buckets ``bucket - 288 .. bucket - 1``). It ignores the current bucket, so it is the same
    at every moment of a bucket and callers may cache it per bucket."""
    keys = store.active_keys(A_VIEW, bucket - _DAY)
    if not keys:
        return np.zeros(0, dtype=np.int64)
    views = store.window_counts(A_VIEW, keys, bucket - 1, (_DAY,))[:, 0]
    clicks = store.window_counts(A_CLICK, keys, bucket - 1, (_DAY,))[:, 0]
    return np.sort(clicks[views > 0])


def impression_features(
    store: StateStore,
    uid: Key,
    aids: NDArray[np.int64],
    now: float,
    emb: NDArray[np.floating],
    pool: NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
    """State features of each candidate for user ``uid`` at time ``now``, shape
    ``(len(aids), len(STATE_FEATURES))``. NaN marks an undefined value (filled with the spec
    default at model time). ``emb`` holds unit-length text embeddings indexed by article id."""
    aids = np.asarray(aids, dtype=np.int64)
    n = len(aids)
    out = np.full((n, len(COLUMN)), np.nan)
    b = bucket_of(now)
    meta = store.get_articles(aids)
    cats = meta.cat

    # article: smoothed CTRs with the category's 24 h CTR as prior
    views = store.window_counts(A_VIEW, aids.tolist(), b, _LENGTHS)
    clicks = store.window_counts(A_CLICK, aids.tolist(), b, _LENGTHS)
    ucats = np.unique(cats[cats >= 0])
    prior = np.full(n, DEFAULT_CTR)
    if len(ucats):
        cv = store.window_counts(C_VIEW, ucats.tolist(), b, (_DAY,))[:, 0]
        cc = store.window_counts(C_CLICK, ucats.tolist(), b, (_DAY,))[:, 0]
        cat_ctr = beta_ctr(cc, cv, np.full(len(ucats), DEFAULT_CTR), KAPPA_CATEGORY)
        has = cats >= 0
        prior[has] = cat_ctr[np.searchsorted(ucats, cats[has])]
    for j, name in enumerate(("art_ctr_1h", "art_ctr_6h", "art_ctr_24h")):
        out[:, COLUMN[name]] = beta_ctr(clicks[:, j], views[:, j], prior, KAPPA_ARTICLE)

    pool_vals = pool if pool is not None else pool_snapshot(store, b)
    own = store.window_counts(A_CLICK, aids.tolist(), b - 1, (_DAY,))[:, 0]
    out[:, COLUMN["art_pop_pct_24h"]] = percentile_in(pool_vals, own)
    out[:, COLUMN["art_age_hours"]] = np.maximum(now - meta.first_seen, 0.0) / 3600.0
    out[:, COLUMN["art_title_len"]] = meta.title_len

    # user
    fatigue = np.full(n, np.nan)
    if len(ucats):
        ukeys: list[Key] = [(uid, int(c)) for c in ucats]
        uv = store.window_counts(UC_VIEW, ukeys, b, (_DAY,))[:, 0]
        uc = store.window_counts(UC_CLICK, ukeys, b, (_DAY,))[:, 0]
        per_cat = np.maximum(uv - uc, 0).astype(np.float64)
        has = cats >= 0
        fatigue[has] = per_cat[np.searchsorted(ucats, cats[has])]
    out[:, COLUMN["user_fatigue_cat_24h"]] = fatigue

    state = store.get_user(uid)
    if state is None:
        out[:, COLUMN["user_hist_len"]] = 0.0
        out[:, COLUMN["user_is_pseudo"]] = 0.0
        out[:, COLUMN["user_sess_clicks_30m"]] = 0.0
        out[:, COLUMN["pair_top_cat"]] = 0.0
        return out

    out[:, COLUMN["user_hist_len"]] = float(state.n_clicks)
    out[:, COLUMN["user_is_pseudo"]] = 1.0 if state.pseudo else 0.0
    ts = np.frombuffer(state.hist_ts, dtype=np.float64) if len(state.hist_ts) else np.zeros(0)
    kind = np.frombuffer(state.hist_kind, dtype=np.int8) if len(state.hist_kind) else np.zeros(0)
    in_session = (kind == KIND_CLICK) & (ts > now - SESSION_SECONDS) & (ts <= now)
    out[:, COLUMN["user_sess_clicks_30m"]] = float(in_session.sum())

    aff = state.aff
    total = aff.get(TOTAL, 0.0)
    if total > 0:
        aff_cat = np.array([aff.get(int(c), 0.0) if c >= 0 else np.nan for c in cats.tolist()])
        aff_sub = np.array(
            [aff.get(SUB_OFFSET + int(s), 0.0) if s >= 0 else np.nan for s in meta.sub.tolist()]
        )
        out[:, COLUMN["user_aff_cat"]] = aff_cat / total
        out[:, COLUMN["user_aff_subcat"]] = aff_sub / total
    cat_keys = [k for k in aff if 0 <= k < SUB_OFFSET]
    if cat_keys:
        top = min(cat_keys, key=lambda k: (-aff[k], k))  # largest affinity, then smallest code
        out[:, COLUMN["pair_top_cat"]] = (cats == top).astype(np.float64)
    else:
        out[:, COLUMN["pair_top_cat"]] = 0.0

    if len(state.hist_items):
        hist = np.frombuffer(state.hist_items, dtype=np.int64)
        # float64: a float32 BLAS product depends on thread count and CPU in the last bits,
        # which would make offline and live features (and two offline runs) disagree.
        h = np.asarray(emb[hist], dtype=np.float64)
        c = np.asarray(emb[aids], dtype=np.float64)
        cos = c @ h.T
        out[:, COLUMN["pair_hist_cos_max"]] = cos.max(axis=1)
        out[:, COLUMN["pair_hist_cos_mean"]] = cos.mean(axis=1)
    return out
