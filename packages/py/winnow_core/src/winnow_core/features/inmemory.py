"""In-memory ``StateStore`` for offline replay.

Each counter is a cumulative series: sorted buckets with the running total through each
bucket, so a window sum is two binary searches. Buckets older than ``RETAIN_BUCKETS`` before
the newest one are folded into a base total; no query looks that far back.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from winnow_core.features.spec import RETAIN_BUCKETS
from winnow_core.features.state import ArticleBatch, Key, UserState

_PRUNE_SLACK = 64  # fold old buckets in batches, not on every increment


class _Series:
    __slots__ = ("base", "buckets", "cum")

    def __init__(self) -> None:
        self.base = 0
        self.buckets: list[int] = []
        self.cum: list[int] = []

    def add(self, bucket: int, n: int) -> None:
        bs, cum = self.buckets, self.cum
        if bs and bs[-1] == bucket:
            cum[-1] += n
        elif not bs or bs[-1] < bucket:
            cum.append((cum[-1] if cum else self.base) + n)
            bs.append(bucket)
            if bs[0] < bucket - RETAIN_BUCKETS - _PRUNE_SLACK:
                self.fold(bucket - RETAIN_BUCKETS)
        else:  # out of order: insert, then shift the later totals
            i = bisect_left(bs, bucket)
            if bs[i] != bucket:
                bs.insert(i, bucket)
                cum.insert(i, cum[i - 1] if i else self.base)
            for j in range(i, len(cum)):
                cum[j] += n

    def fold(self, before: int) -> None:
        cut = bisect_left(self.buckets, before)
        if cut:
            self.base = self.cum[cut - 1]
            del self.buckets[:cut]
            del self.cum[:cut]

    def through(self, bucket: int) -> int:
        """Total count in buckets ``<= bucket``."""
        i = bisect_right(self.buckets, bucket)
        return self.cum[i - 1] if i else self.base


class InMemoryStateStore:
    def __init__(self) -> None:
        self._series: dict[str, dict[Key, _Series]] = {}
        self._last: dict[str, dict[Key, int]] = {}
        self._users: dict[Key, UserState] = {}
        self._n_rows = 0
        self._known = np.zeros(0, dtype=np.bool_)
        self._cat = np.zeros(0, dtype=np.int64)
        self._sub = np.zeros(0, dtype=np.int64)
        self._first = np.zeros(0, dtype=np.float64)
        self._tlen = np.zeros(0, dtype=np.float64)

    # ------------------------------------------------------------------ articles
    def _grow(self, n: int) -> None:
        if n <= self._n_rows:
            return
        size = max(n, 2 * self._n_rows)
        pad = size - self._n_rows
        self._known = np.concatenate([self._known, np.zeros(pad, dtype=np.bool_)])
        self._cat = np.concatenate([self._cat, np.full(pad, -1, dtype=np.int64)])
        self._sub = np.concatenate([self._sub, np.full(pad, -1, dtype=np.int64)])
        self._first = np.concatenate([self._first, np.full(pad, np.nan)])
        self._tlen = np.concatenate([self._tlen, np.full(pad, np.nan)])
        self._n_rows = size

    def put_articles(
        self,
        aids: Sequence[int],
        cat: Sequence[int],
        sub: Sequence[int],
        first_seen: Sequence[float],
        title_len: Sequence[float],
    ) -> None:
        idx = np.asarray(aids, dtype=np.int64)
        if len(idx) == 0:
            return
        self._grow(int(idx.max()) + 1)
        self._known[idx] = True
        self._cat[idx] = np.asarray(cat, dtype=np.int64)
        self._sub[idx] = np.asarray(sub, dtype=np.int64)
        self._first[idx] = np.asarray(first_seen, dtype=np.float64)
        self._tlen[idx] = np.asarray(title_len, dtype=np.float64)

    def get_articles(self, aids: NDArray[np.int64]) -> ArticleBatch:
        aids = np.asarray(aids, dtype=np.int64)
        if not self._n_rows:
            n = len(aids)
            nan = np.full(n, np.nan)
            minus = np.full(n, -1, dtype=np.int64)
            return ArticleBatch(np.zeros(n, dtype=np.bool_), minus, minus.copy(), nan, nan.copy())
        inside = (aids >= 0) & (aids < self._n_rows)
        safe = np.where(inside, aids, 0)
        known = inside & self._known[safe]
        return ArticleBatch(
            known=known,
            cat=np.where(known, self._cat[safe], -1),
            sub=np.where(known, self._sub[safe], -1),
            first_seen=np.where(known, self._first[safe], np.nan),
            title_len=np.where(known, self._tlen[safe], np.nan),
        )

    # ------------------------------------------------------------------ counters
    def incr(self, ns: str, keys: Sequence[Key], amounts: Sequence[int], bucket: int) -> None:
        series = self._series.setdefault(ns, {})
        last = self._last.setdefault(ns, {})
        for k, n in zip(keys, amounts, strict=True):
            s = series.get(k)
            if s is None:
                s = series[k] = _Series()
            s.add(bucket, int(n))
            prev = last.get(k)
            if prev is None or prev < bucket:
                last[k] = bucket

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        series = self._series.get(ns, {})
        get = series.get
        lows = [last_bucket - n for n in lengths]
        zero = [0] * len(lengths)
        rows: list[list[int]] = []
        append = rows.append
        for k in keys:  # inlined _Series.through: this loop is the replay's hot path
            s = get(k)
            if s is None:
                append(zero)
                continue
            bs, cum, base = s.buckets, s.cum, s.base
            i = bisect_right(bs, last_bucket)
            hi = cum[i - 1] if i else base
            row: list[int] = []
            for lo in lows:
                i = bisect_right(bs, lo)
                row.append(hi - (cum[i - 1] if i else base))
            append(row)
        return np.array(rows, dtype=np.int64).reshape(len(keys), len(lengths))

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        return [k for k, b in self._last.get(ns, {}).items() if b >= first_bucket]

    def prune(self, before_bucket: int) -> None:
        for ns, last in self._last.items():
            series = self._series[ns]
            stale = [k for k, b in last.items() if b < before_bucket]
            for k in stale:
                del last[k]
                del series[k]

    # ------------------------------------------------------------------ users
    def get_user(self, uid: Key) -> UserState | None:
        return self._users.get(uid)

    def put_user(self, uid: Key, state: UserState) -> None:
        self._users[uid] = state

    @property
    def n_users(self) -> int:
        return len(self._users)
