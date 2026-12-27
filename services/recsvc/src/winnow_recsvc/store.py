"""Feature state for serving: Redis, with article metadata answered from the catalog.

Article metadata (category codes, first-seen time, title length) never changes after ingestion
and the catalog holds the same values that are written to Redis, so reading it from memory
gives identical features without a Redis round trip. Everything else (counters, user state)
comes from Redis. The pool snapshot ignores the current 5-minute bucket (see ``pool_snapshot``)
and is cached per bucket and counter copy.

Article and category counters (the article-feature inputs) are read from an in-process copy
refreshed from Redis every ``CACHE_SECONDS`` (``CounterCache``), so a request does not wait on
hundreds of hash reads. A counter can therefore lag Redis by up to that long; user counters and
user state are always read live.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import redis
from numpy.typing import NDArray

from winnow_core.features.compute import pool_snapshot
from winnow_core.features.redis_store import RedisStateStore, key_str
from winnow_core.features.spec import (
    A_CLICK,
    A_VIEW,
    C_CLICK,
    C_VIEW,
    RETAIN_BUCKETS,
    UC_CLICK,
    UC_VIEW,
    bucket_of,
)
from winnow_core.features.state import ArticleBatch, Key, UserState
from winnow_recsvc.catalog import Catalog

CACHED = (A_VIEW, A_CLICK, C_VIEW, C_CLICK)
CACHE_SECONDS = 5.0


@dataclass(frozen=True)
class CounterCache:
    """Counts of the cached namespaces in buckets ``first .. last`` (inclusive), as prefix
    sums so any window is two lookups."""

    first: int
    last: int
    rows: dict[str, dict[Key, int]]  # ns -> key (int or str, as parsed) -> row
    csum: dict[str, NDArray[np.int64]]  # ns -> (n_keys, last - first + 2) prefix sums
    newest: dict[str, NDArray[np.int64]]  # ns -> newest bucket with a count, per row
    made: float  # monotonic time
    wall: float  # epoch seconds the copy was read at: it holds what Redis had by then

    def covers(self, last_bucket: int) -> bool:
        return self.first <= last_bucket - RETAIN_BUCKETS + 1 and last_bucket <= self.last

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        rows = self.rows[ns]
        idx = np.fromiter((rows.get(k, -1) for k in keys), dtype=np.int64, count=len(keys))
        out = np.zeros((len(keys), len(lengths)), dtype=np.int64)
        has = idx >= 0
        if not has.any():
            return out
        cs = self.csum[ns][idx[has]]
        hi = last_bucket - self.first + 1  # prefix index one past the last bucket
        for j, n in enumerate(lengths):
            out[has, j] = cs[:, hi] - cs[:, max(hi - n, 0)]
        return out

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        newest = self.newest[ns]
        return [k for k, r in self.rows[ns].items() if newest[r] >= first_bucket]


def _parse(s: str) -> Key:
    return int(s) if s.lstrip("-").isdigit() else s


def load_counter_cache(client: redis.Redis, now: float | None = None) -> CounterCache:
    """Every counter of the cached namespaces with a count in the retained window."""
    now = time.time() if now is None else now
    last = bucket_of(now) + 1  # one bucket of slack for requests just after the refresh
    first = last - RETAIN_BUCKETS - 1
    rows: dict[str, dict[Key, int]] = {}
    csum: dict[str, NDArray[np.int64]] = {}
    newest: dict[str, NDArray[np.int64]] = {}
    width = last - first + 1
    for ns in CACHED:
        members = [str(m) for m in client.zrangebyscore(f"act:{ns}", first, "+inf")]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]
        mat = np.zeros((len(members), width), dtype=np.int64)
        top = np.full(len(members), -(2**62), dtype=np.int64)
        for start in range(0, len(members), 2000):
            pipe = client.pipeline(transaction=False)
            for m in members[start : start + 2000]:
                pipe.hgetall(f"cnt:{ns}:{m}")
            for i, fields in enumerate(pipe.execute(), start=start):
                for b_s, v in dict(fields).items():
                    b = int(b_s)
                    if first <= b <= last:
                        mat[i, b - first] += int(v)
                        top[i] = max(top[i], b)
        rows[ns] = {_parse(m): i for i, m in enumerate(members)}
        csum[ns] = np.concatenate(
            [np.zeros((len(members), 1), dtype=np.int64), np.cumsum(mat, axis=1)], axis=1
        )
        newest[ns] = top
    return CounterCache(first, last, rows, csum, newest, time.monotonic(), now)


def seen_key(uid: str) -> str:
    return f"u:{uid}:seen"


def hidden_key(uid: str) -> str:
    return f"u:{uid}:hidden"


class ServingStore:
    def __init__(self, client: redis.Redis, catalog: Catalog) -> None:
        self.redis = RedisStateStore(client)
        self.r = client
        self.catalog = catalog
        self._pool: tuple[int, CounterCache | None, NDArray[np.int64]] | None = None
        self._pool_lock = threading.Lock()
        self.cache: CounterCache | None = None
        self.cache_seconds = CACHE_SECONDS

    def refresh_cache(self, now: float | None = None) -> None:
        self.cache = load_counter_cache(self.r, now)

    def _cached(self, ns: str, last_bucket: int | None) -> CounterCache | None:
        c = self.cache
        if c is None or ns not in CACHED:
            return None
        if last_bucket is not None and not c.covers(last_bucket):
            return None
        if time.monotonic() - c.made > 3 * self.cache_seconds:  # refresh loop stalled
            return None
        return c

    def counters_as_of(self, now: float) -> float:
        """When the article and category counters a request at ``now`` reads were current:
        the cache's read time, or ``now`` when the request falls back to Redis. Logged with
        each page so the skew check can replay the counters to the same moment."""
        c = self._cached(CACHED[0], bucket_of(now))
        return now if c is None else c.wall

    # metadata from memory
    def get_articles(self, aids: NDArray[np.int64]) -> ArticleBatch:
        c = self.catalog
        rows = c.rows(np.asarray(aids, dtype=np.int64))
        known = rows >= 0
        safe = np.where(known, rows, 0)
        if len(c) == 0:
            n = len(rows)
            return ArticleBatch(
                known=known,
                cat=np.full(n, -1, dtype=np.int64),
                sub=np.full(n, -1, dtype=np.int64),
                first_seen=np.full(n, np.nan),
                title_len=np.full(n, np.nan),
            )
        return ArticleBatch(
            known=known,
            cat=np.where(known, c.cat[safe], -1).astype(np.int64),
            sub=np.where(known, c.sub[safe], -1).astype(np.int64),
            first_seen=np.where(known, c.first_seen[safe], np.nan),
            title_len=np.where(known, c.title_len[safe], np.nan),
        )

    def put_articles(
        self,
        aids: Sequence[int],
        cat: Sequence[int],
        sub: Sequence[int],
        first_seen: Sequence[float],
        title_len: Sequence[float],
    ) -> None:
        self.redis.put_articles(aids, cat, sub, first_seen, title_len)

    # everything else from Redis
    def incr(self, ns: str, keys: Sequence[Key], amounts: Sequence[int], bucket: int) -> None:
        self.redis.incr(ns, keys, amounts, bucket)

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        c = self._cached(ns, last_bucket)
        if c is not None:
            return c.window_counts(ns, keys, last_bucket, lengths)
        return self.redis.window_counts(ns, keys, last_bucket, lengths)

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        c = self._cached(ns, None)
        if c is not None and c.first <= first_bucket:
            return c.active_keys(ns, first_bucket)
        return self.redis.active_keys(ns, first_bucket)

    def prune(self, before_bucket: int) -> None:
        self.redis.prune(before_bucket)

    def get_user(self, uid: Key) -> UserState | None:
        return self.redis.get_user(uid)

    def put_user(self, uid: Key, state: UserState) -> None:
        self.redis.put_user(uid, state)

    def pool(self, bucket: int) -> NDArray[np.int64]:
        """The pool snapshot for ``bucket``, kept until the bucket or the counter copy changes,
        so it always comes from the same copy as the counters (``counters_as_of``)."""
        source = self._cached(CACHED[0], None)
        cached = self._pool
        if cached is not None and cached[0] == bucket and cached[1] is source:
            return cached[2]
        with self._pool_lock:
            cached = self._pool
            if cached is not None and cached[0] == bucket and cached[1] is source:
                return cached[2]
            vals = pool_snapshot(self, bucket)
            self._pool = (bucket, source, vals)
            return vals

    def excluded(self, uid: str, now: float) -> set[int]:
        """Articles the user saw in the last 24 h or marked "not interested"."""
        pipe = self.r.pipeline(transaction=False)
        pipe.zrangebyscore(seen_key(uid), now - 86400.0, "+inf")
        pipe.smembers(hidden_key(uid))
        seen, hidden = pipe.execute()
        return {int(x) for x in seen} | {int(x) for x in hidden}


def _window(fields: dict[str, str], last_bucket: int, lengths: Sequence[int]) -> list[int]:
    if not fields:
        return [0] * len(lengths)
    bs = np.array([int(b) for b in fields], dtype=np.int64)
    cs = np.array([int(v) for v in fields.values()], dtype=np.int64)
    return [int(cs[(bs <= last_bucket) & (bs > last_bucket - n)].sum()) for n in lengths]


class RequestStore:
    """One request's view of the serving store: the user's state, seen and hidden sets and
    per-category counters are read in one round trip (:meth:`prefetch`) and answered from
    memory afterwards; everything else goes to the ``ServingStore``."""

    def __init__(self, base: ServingStore, uid: str, n_categories: int) -> None:
        self.base, self.uid = base, uid
        self.n_categories = n_categories
        self.user: UserState | None = None
        self.excluded: set[int] = set()
        self.user_counts: dict[str, dict[str, dict[str, str]]] = {}

    def prefetch(self, now: float) -> None:
        uid = self.uid
        pipe = self.base.r.pipeline(transaction=False)
        pipe.zrangebyscore(seen_key(uid), now - 86400.0, "+inf")
        pipe.smembers(hidden_key(uid))
        RedisStateStore.user_reads(pipe, uid)
        for ns in (UC_VIEW, UC_CLICK):
            for c in range(self.n_categories):
                pipe.hgetall(f"cnt:{ns}:{key_str((uid, c))}")
        res = pipe.execute()
        self.excluded = {int(x) for x in res[0]} | {int(x) for x in res[1]}
        try:
            self.user = RedisStateStore.parse_user(res[2:5])
        except (ValueError, KeyError):  # corrupt state: serve as a new user
            self.user = None
        k = 5
        for ns in (UC_VIEW, UC_CLICK):
            self.user_counts[ns] = {}
            for c in range(self.n_categories):
                self.user_counts[ns][key_str((uid, c))] = dict(res[k])
                k += 1

    def get_articles(self, aids: NDArray[np.int64]) -> ArticleBatch:
        return self.base.get_articles(aids)

    def put_articles(
        self,
        aids: Sequence[int],
        cat: Sequence[int],
        sub: Sequence[int],
        first_seen: Sequence[float],
        title_len: Sequence[float],
    ) -> None:
        self.base.put_articles(aids, cat, sub, first_seen, title_len)

    def incr(self, ns: str, keys: Sequence[Key], amounts: Sequence[int], bucket: int) -> None:
        self.base.incr(ns, keys, amounts, bucket)

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        mine = self.user_counts.get(ns)
        if mine is not None and all(key_str(k) in mine for k in keys):
            return np.array(
                [_window(mine[key_str(k)], last_bucket, lengths) for k in keys], dtype=np.int64
            ).reshape(len(keys), len(lengths))
        return self.base.window_counts(ns, keys, last_bucket, lengths)

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        return self.base.active_keys(ns, first_bucket)

    def prune(self, before_bucket: int) -> None:
        self.base.prune(before_bucket)

    def get_user(self, uid: Key) -> UserState | None:
        if key_str(uid) == self.uid:
            return self.user
        return self.base.get_user(uid)

    def put_user(self, uid: Key, state: UserState) -> None:
        self.base.put_user(uid, state)
