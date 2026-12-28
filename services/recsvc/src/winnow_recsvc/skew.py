"""Training/serving skew check: are the features recsvc served the ones the logs imply?

recsvc logs the raw state features of a sample of the items it serves (``feed_items.features``,
``feature_log_rate`` in ``config/serving.yaml``) together with its own clock for the page
(``feed_requests.as_of``). This check rebuilds the same state offline, from Postgres alone:

* every logged event (``events``, server time), applied with the shared ``apply_event`` that
  the featurizer and the offline training tables use;
* each reader's onboarding pseudo-history (``users.seeded_items`` at ``users.seeded_at``),
  seeded the way recsvc seeds it;
* article metadata and text embeddings through recsvc's own loader and catalog code.

Each logged page is recomputed with ``impression_features`` and compared value by value. User
state is replayed up to the page's ``as_of``. Article and category counters are replayed up to
its ``counters_as_of``: recsvc reads those from a copy of Redis refreshed every few seconds
(``winnow_recsvc.store.CounterCache``), and logs when the copy it used was read. A value matches when both are undefined or they differ by at most ``ABS_TOL`` plus
``REL_TOL`` of the logged value. The check passes when at least ``PASS_RATE`` of the values
match, and its result is stored in ``skew_checks`` (the admin page shows the latest).

Known, expected sources of small differences, which this check is meant to make visible: the
featurizer applies an event a few milliseconds after it is logged (an event logged just before a
page or a counter read may not have reached Redis yet).

Readers who delete their data or reset lose their events, but the global article and topic
counters keep them. The API therefore first adds their views and clicks to
``deleted_event_counts``, counted per article and event time with no reader id, and the replay
applies those counts to the article and topic counters at their time, like any other event.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import psycopg
from numpy.typing import NDArray
from psycopg.types.json import Jsonb

from winnow_core.features.compute import (
    EVENT_TYPES,
    Event,
    apply_event,
    impression_features,
    pool_snapshot,
    seed_user,
)
from winnow_core.features.inmemory import InMemoryStateStore
from winnow_core.features.spec import (
    A_CLICK,
    A_VIEW,
    C_CLICK,
    C_VIEW,
    KIND_PSEUDO,
    STATE_FEATURE_NAMES,
    STATE_FEATURES,
    bucket_of,
)
from winnow_core.features.state import ArticleBatch, Key, UserState
from winnow_recsvc.bundle import Bundle
from winnow_recsvc.catalog import Catalog
from winnow_recsvc.db import load_articles
from winnow_recsvc.store import CACHED

ABS_TOL = 1e-6
REL_TOL = 1e-6
PASS_RATE = 0.999
GROUP = {f.name: f.group for f in STATE_FEATURES}


@dataclass(frozen=True)
class LoggedPage:
    request_id: str
    user_id: str
    as_of: float
    counters_as_of: float
    article_ids: list[int]
    features: list[dict[str, float | None]]


@dataclass
class SkewReport:
    n_pages: int = 0
    n_values: int = 0
    n_match: int = 0
    max_abs_diff: float = 0.0
    mismatches: Counter[str] = field(default_factory=Counter)
    values_by_group: Counter[str] = field(default_factory=Counter)
    mismatches_by_group: Counter[str] = field(default_factory=Counter)

    @property
    def pass_rate(self) -> float | None:
        return self.n_match / self.n_values if self.n_values else None

    @property
    def ok(self) -> bool:
        rate = self.pass_rate
        return rate is None or rate >= PASS_RATE

    def details(self) -> dict[str, Any]:
        return {
            "pages": self.n_pages,
            "pass_rate_needed": PASS_RATE,
            "tolerance": {"abs": ABS_TOL, "rel": REL_TOL},
            "mismatches_by_feature": dict(self.mismatches.most_common()),
            "pass_rate_by_group": {
                g: round(1 - self.mismatches_by_group[g] / n, 6)
                for g, n in sorted(self.values_by_group.items())
            },
            "note": None if self.n_values else "no logged features in the window",
        }


def load_logged(conn: psycopg.Connection, since: datetime) -> list[LoggedPage]:
    """Pages from the full pipeline with at least one logged item, oldest first."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT r.id::text, r.user_id::text, extract(epoch FROM r.as_of)::float8,
                      extract(epoch FROM coalesce(r.counters_as_of, r.as_of))::float8,
                      array_agg(i.article_id ORDER BY i.position),
                      array_agg(i.features ORDER BY i.position)
                 FROM feed_requests r JOIN feed_items i ON i.request_id = r.id
                WHERE r.at >= %s AND r.as_of IS NOT NULL AND NOT r.fallback
                  AND i.features IS NOT NULL
                GROUP BY r.id ORDER BY 3""",
            (since,),
        )
        return [
            LoggedPage(
                r[0], r[1], float(r[2]), min(float(r[3]), float(r[2])), list(r[4]), list(r[5])
            )
            for r in cur
        ]


@dataclass(frozen=True)
class _Op:
    ts: float
    order: int  # seeds before events at the same instant, then log order
    user: str
    kind: str  # "seed", an event type, or "deleted_view" / "deleted_click"
    articles: tuple[int, ...]
    n: int = 1  # how many events a deleted_* op stands for


def load_history(conn: psycopg.Connection, until: float) -> list[_Op]:
    """Every seed, every featurizer-visible event and every anonymous total of deleted events
    up to ``until``, in time order."""
    ops: list[_Op] = []
    end = datetime.fromtimestamp(until, tz=UTC)
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id::text, extract(epoch FROM seeded_at)::float8, seeded_items FROM users
                WHERE seeded_at IS NOT NULL AND seeded_at <= %s""",
            (end,),
        )
        for uid, ts, items in cur:
            ops.append(_Op(float(ts), 0, uid, "seed", tuple(int(a) for a in items or [])))
        cur.execute(
            """SELECT user_id::text, extract(epoch FROM at)::float8, type, article_id FROM events
                WHERE at <= %s AND article_id IS NOT NULL AND type = ANY(%s)
                ORDER BY at, id""",
            (end, list(EVENT_TYPES)),
        )
        for k, (uid, ts, etype, aid) in enumerate(cur):
            ops.append(_Op(float(ts), 1 + k, uid, str(etype), (int(aid),)))
        cur.execute(
            """SELECT extract(epoch FROM at)::float8, type, article_id, n
                 FROM deleted_event_counts WHERE at <= %s""",
            (end,),
        )
        for ts, etype, aid, n in cur:
            ops.append(_Op(float(ts), 1, "", f"deleted_{etype}", (int(aid),), int(n)))
    ops.sort(key=lambda o: (o.ts, o.order))
    return ops


class _Replay:
    """Two in-memory stores read as one: user state from ``live`` (replayed up to the page's
    time), the namespaces recsvc caches from ``counters`` (replayed up to the cache's read
    time), the way ``ServingStore`` reads them."""

    def __init__(self, live: InMemoryStateStore, counters: InMemoryStateStore) -> None:
        self.live, self.counters = live, counters

    def _for(self, ns: str) -> InMemoryStateStore:
        return self.counters if ns in CACHED else self.live

    def put_articles(
        self,
        aids: Sequence[int],
        cat: Sequence[int],
        sub: Sequence[int],
        first_seen: Sequence[float],
        title_len: Sequence[float],
    ) -> None:
        for st in (self.live, self.counters):
            st.put_articles(aids, cat, sub, first_seen, title_len)

    def get_articles(self, aids: NDArray[np.int64]) -> ArticleBatch:
        return self.live.get_articles(aids)

    def incr(self, ns: str, keys: Sequence[Key], amounts: Sequence[int], bucket: int) -> None:
        raise NotImplementedError("the replay applies events to each store directly")

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        return self._for(ns).window_counts(ns, keys, last_bucket, lengths)

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        return self._for(ns).active_keys(ns, first_bucket)

    def prune(self, before_bucket: int) -> None:
        for st in (self.live, self.counters):
            st.prune(before_bucket)

    def get_user(self, uid: Key) -> UserState | None:
        return self.live.get_user(uid)

    def put_user(self, uid: Key, state: UserState) -> None:
        self.live.put_user(uid, state)


_DELETED = {"deleted_view": (A_VIEW, C_VIEW), "deleted_click": (A_CLICK, C_CLICK)}


def _apply(store: InMemoryStateStore, op: _Op) -> None:
    if op.kind in _DELETED:
        # Only the global counters: the reader is gone, and so is everything per reader.
        art_ns, cat_ns = _DELETED[op.kind]
        aid, b = op.articles[0], bucket_of(op.ts)
        cat = int(store.get_articles(np.array([aid], dtype=np.int64)).cat[0])
        store.incr(art_ns, [aid], [op.n], b)
        if cat >= 0:
            store.incr(cat_ns, [cat], [op.n], b)
    elif op.kind == "seed":
        # recsvc seeds oldest first: the stored list is newest topic first.
        seed_user(store, op.user, list(reversed(op.articles)), op.ts, KIND_PSEUDO)
    else:
        apply_event(store, Event(op.kind, op.user, op.articles[0], op.ts))


def _matches(logged: float | None, recomputed: float) -> tuple[bool, float]:
    if logged is None or math.isnan(logged):
        return math.isnan(recomputed), 0.0
    if math.isnan(recomputed):
        return False, math.inf
    diff = abs(recomputed - logged)
    return diff <= ABS_TOL + REL_TOL * abs(logged), diff


def check(conn: psycopg.Connection, bundle: Bundle, since: datetime) -> SkewReport:
    report = SkewReport()
    pages = load_logged(conn, since)
    if not pages:
        return report
    ops = load_history(conn, pages[-1].as_of)
    aids = sorted({a for p in pages for a in p.article_ids} | {a for o in ops for a in o.articles})
    catalog, _ = Catalog(bundle.dim).extended(load_articles(conn, bundle, ids=aids))
    store = _Replay(InMemoryStateStore(), InMemoryStateStore())
    store.put_articles(
        catalog.ids.tolist(),
        catalog.cat.tolist(),
        catalog.sub.tolist(),
        catalog.first_seen.tolist(),
        catalog.title_len.tolist(),
    )
    k_live = k_counters = 0
    for page in pages:
        # The featurizer had applied what was logged before recsvc read Redis: user state at
        # as_of, the cached counters when their copy was read.
        while k_live < len(ops) and ops[k_live].ts < page.as_of:
            _apply(store.live, ops[k_live])
            k_live += 1
        while k_counters < len(ops) and ops[k_counters].ts < page.counters_as_of:
            if ops[k_counters].kind != "seed":  # seeds change user state only
                _apply(store.counters, ops[k_counters])
            k_counters += 1
        raw = impression_features(
            store,
            page.user_id,
            np.asarray(page.article_ids, dtype=np.int64),
            page.as_of,
            catalog.emb_by_aid,
            pool=pool_snapshot(store, bucket_of(page.as_of)),
        )
        report.n_pages += 1
        for row, logged in zip(raw, page.features, strict=True):
            for j, name in enumerate(STATE_FEATURE_NAMES):
                ok, diff = _matches(logged.get(name), float(row[j]))
                group = GROUP[name]
                report.n_values += 1
                report.values_by_group[group] += 1
                if ok:
                    report.n_match += 1
                else:
                    report.mismatches[name] += 1
                    report.mismatches_by_group[group] += 1
                if math.isfinite(diff):
                    report.max_abs_diff = max(report.max_abs_diff, diff)
    return report


def store_result(conn: psycopg.Connection, report: SkewReport) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO skew_checks (n_values, max_abs_diff, pass_rate, ok, details)
               VALUES (%s, %s, %s, %s, %s)""",
            (
                report.n_values,
                report.max_abs_diff if report.n_values else None,
                report.pass_rate,
                report.ok,
                Jsonb(report.details()),
            ),
        )
    conn.commit()


def window_start(hours: float, now: datetime | None = None) -> datetime:
    return (now or datetime.now(UTC)) - timedelta(hours=hours)
