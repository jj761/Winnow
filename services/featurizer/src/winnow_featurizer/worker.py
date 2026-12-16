"""Online featurizer: applies user events from the Redis Stream ``events`` to feature state.

* Consumer group ``featurizer``; each worker is one consumer. Delivery is at least once: a
  message is acknowledged only after it is applied, and messages left pending by a crashed
  consumer are claimed after ``CLAIM_IDLE_MS``.
* Batches: a read of up to ``count`` messages is applied in memory (``BatchStore``) and written
  back in one MULTI/EXEC transaction together with the ids of the applied events, so a batch's
  state changes and its idempotency marks land together or not at all.
* Idempotency: an applied event id is remembered for 48 h (``ev:{id}``), so a redelivered
  message is acknowledged without being applied again.
* The same ``apply_event`` as the offline replay updates counters and user state. On top of
  that the worker keeps the serving filters: ``u:{uid}:seen`` (articles viewed or clicked, 24 h)
  and ``u:{uid}:hidden`` (articles marked "not interested").
* Lag (event time -> applied) is exported as a Prometheus gauge; ``/metrics`` on
  ``FEATURIZER_METRICS_PORT``.

Stream entry fields: ``id`` (event uuid), ``type`` (view | click | not_interested | return),
``user_id``, ``article_id``, ``at`` (epoch seconds, server time).
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import redis
from numpy.typing import NDArray
from prometheus_client import Counter, Gauge, start_http_server
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from winnow_core.features.compute import EVENT_TYPES, Event, apply_event
from winnow_core.features.redis_store import RedisStateStore, key_str
from winnow_core.features.spec import RETAIN_BUCKETS, bucket_of
from winnow_core.features.state import ArticleBatch, Key, UserState

log = logging.getLogger("featurizer")

STREAM = "events"
GROUP = "featurizer"
IDEMPOTENCY_TTL = 48 * 3600
SEEN_SECONDS = 24 * 3600
CLAIM_IDLE_MS = 60_000
PRUNE_EVERY_SECONDS = 600

APPLIED = Counter("featurizer_events_total", "Events applied", ["type"])
DUPLICATES = Counter("featurizer_duplicates_total", "Redelivered events skipped")
INVALID = Counter("featurizer_invalid_total", "Malformed events acknowledged and dropped")
LAG = Gauge("featurizer_lag_seconds", "Event time to applied, last event")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    redis_url: str = Field(description="Redis with the events stream and feature state")
    featurizer_metrics_port: int = 8001
    featurizer_consumer: str = Field(
        default_factory=lambda: f"{socket.gethostname()}-{os.getpid()}"
    )


@dataclass(frozen=True)
class Parsed:
    event_id: str
    type: str
    user_id: str
    article_id: int | None
    at: float


def parse(fields: dict[str, str]) -> Parsed:
    """Raises ValueError for a malformed entry."""
    etype = fields.get("type", "")
    if etype not in (*EVENT_TYPES, "return"):
        raise ValueError(f"unknown event type {etype!r}")
    eid, uid = fields.get("id", ""), fields.get("user_id", "")
    if not eid or not uid:
        raise ValueError("event without id or user_id")
    aid_s = fields.get("article_id", "")
    aid = int(aid_s) if aid_s not in ("", "None") else None
    if etype in EVENT_TYPES and aid is None:
        raise ValueError(f"{etype} event without article_id")
    return Parsed(eid, etype, uid, aid, float(fields["at"]))


class BatchStore:
    """A ``StateStore`` view for applying one batch: article metadata and user states are read
    once, counter increments and user writes are buffered and queued by :meth:`flush`.
    Applying events here then flushing equals applying them one by one to Redis."""

    def __init__(self, base: RedisStateStore, users: dict[str, UserState | None]) -> None:
        self.base = base
        self.users = users
        self.meta: dict[int, tuple[int, int, float, float]] = {}
        self.ops: list[tuple[str, Key, int, int]] = []
        self.dirty: set[str] = set()

    def load_meta(self, aids: Sequence[int]) -> None:
        missing = sorted({int(a) for a in aids} - self.meta.keys())
        if not missing:
            return
        got = self.base.get_articles(np.array(missing, dtype=np.int64))
        for i, a in enumerate(missing):
            self.meta[a] = (
                int(got.cat[i]),
                int(got.sub[i]),
                float(got.first_seen[i]),
                float(got.title_len[i]),
            )

    def get_articles(self, aids: NDArray[np.int64]) -> ArticleBatch:
        ids = [int(a) for a in np.asarray(aids).tolist()]
        self.load_meta(ids)
        rows = [self.meta[a] for a in ids]
        return ArticleBatch(
            known=np.array([r[0] >= 0 or not np.isnan(r[2]) for r in rows], dtype=np.bool_),
            cat=np.array([r[0] for r in rows], dtype=np.int64),
            sub=np.array([r[1] for r in rows], dtype=np.int64),
            first_seen=np.array([r[2] for r in rows], dtype=np.float64),
            title_len=np.array([r[3] for r in rows], dtype=np.float64),
        )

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
        self.ops += [(ns, k, int(n), bucket) for k, n in zip(keys, amounts, strict=True)]

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        raise NotImplementedError("the featurizer only writes counters")

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        raise NotImplementedError("the featurizer only writes counters")

    def prune(self, before_bucket: int) -> None:
        self.base.prune(before_bucket)

    def get_user(self, uid: Key) -> UserState | None:
        u = key_str(uid)
        if u not in self.users:
            self.users[u] = self.base.get_user(u)
        return self.users[u]

    def put_user(self, uid: Key, state: UserState) -> None:
        u = key_str(uid)
        self.users[u] = state
        self.dirty.add(u)

    def flush(self, pipe: Any) -> None:
        for ns, k, n, b in self.ops:
            RedisStateStore.counter_incr(pipe, ns, k, n, b)
        for u in sorted(self.dirty):
            state = self.users[u]
            if state is not None:
                RedisStateStore.user_writes(pipe, u, state)


class Featurizer:
    def __init__(self, client: redis.Redis, consumer: str) -> None:
        self.r = client
        self.store = RedisStateStore(client)
        self.consumer = consumer
        self.last_prune = 0.0

    def ensure_group(self) -> None:
        try:
            self.r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def apply_batch(self, events: list[Parsed]) -> int:
        """Apply events (in order) that were not applied before. Returns how many applied."""
        fresh: list[Parsed] = []
        ids_in_batch: set[str] = set()
        for ev in events:
            if ev.event_id not in ids_in_batch:
                ids_in_batch.add(ev.event_id)
                fresh.append(ev)
        if not fresh:
            return 0
        pipe = self.r.pipeline(transaction=False)
        for ev in fresh:
            pipe.exists(f"ev:{ev.event_id}")
        done_before = pipe.execute()
        todo = [ev for ev, d in zip(fresh, done_before, strict=True) if not d]
        DUPLICATES.inc(len(events) - len(todo))
        if not todo:
            return 0
        click_users = sorted({ev.user_id for ev in todo if ev.type == "click"})
        users = dict(zip(click_users, self.store.get_users(click_users), strict=True))
        batch = BatchStore(self.store, cast(dict[str, UserState | None], users))
        batch.load_meta([ev.article_id for ev in todo if ev.article_id is not None])
        for ev in todo:
            if ev.type in EVENT_TYPES and ev.article_id is not None:
                apply_event(batch, Event(ev.type, ev.user_id, ev.article_id, ev.at))
        tx = self.r.pipeline(transaction=True)
        batch.flush(tx)
        for ev in todo:
            if ev.article_id is not None and ev.type in ("view", "click"):
                seen = f"u:{ev.user_id}:seen"
                tx.zadd(seen, {str(ev.article_id): ev.at}, gt=True)
                tx.zremrangebyscore(seen, "-inf", ev.at - SEEN_SECONDS)
                tx.expire(seen, SEEN_SECONDS)
            elif ev.article_id is not None and ev.type == "not_interested":
                tx.sadd(f"u:{ev.user_id}:hidden", str(ev.article_id))
            tx.set(f"ev:{ev.event_id}", "1", ex=IDEMPOTENCY_TTL)
        tx.execute()
        for ev in todo:
            APPLIED.labels(ev.type).inc()
        LAG.set(max(time.time() - max(ev.at for ev in todo), 0.0))
        return len(todo)

    def handle(self, entries: list[tuple[str, dict[str, str]]]) -> int:
        events: list[Parsed] = []
        for msg_id, fields in entries:
            try:
                events.append(parse(fields))
            except (ValueError, KeyError) as e:
                INVALID.inc()
                log.warning("dropping malformed event %s: %s", msg_id, e)
        n = self.apply_batch(events)
        if entries:
            self.r.xack(STREAM, GROUP, *[m for m, _ in entries])
        return n

    def step(self, block_ms: int = 1000, count: int = 500) -> int:
        """One read (claimed pending messages first, then new ones). Returns events applied."""
        claimed = cast(
            list[Any],
            self.r.xautoclaim(STREAM, GROUP, self.consumer, CLAIM_IDLE_MS, "0-0", count=count),
        )
        pending = [(m, f) for m, f in claimed[1] if f is not None]
        n = self.handle(pending) if pending else 0
        resp = cast(
            list[Any] | None,
            self.r.xreadgroup(GROUP, self.consumer, {STREAM: ">"}, count=count, block=block_ms),
        )
        for _stream, entries in resp or []:
            n += self.handle(entries)
        now = time.time()
        if now - self.last_prune > PRUNE_EVERY_SECONDS:
            self.store.prune(bucket_of(now) - RETAIN_BUCKETS)
            self.last_prune = now
        return n


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()  # pyright: ignore[reportCallIssue]  # values come from the environment
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    worker = Featurizer(client, settings.featurizer_consumer)
    worker.ensure_group()
    start_http_server(settings.featurizer_metrics_port)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    log.info("featurizer %s consuming %s", settings.featurizer_consumer, STREAM)
    while not stop.is_set():
        try:
            worker.step()
        except redis.ConnectionError:
            log.exception("Redis unavailable; retrying")
            stop.wait(2.0)


if __name__ == "__main__":
    run()
