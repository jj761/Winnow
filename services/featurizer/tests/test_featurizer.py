"""The featurizer against the test Redis: batches give the same state as applying events one
by one, redelivered events are not applied twice, and the serving filters are kept."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import numpy as np
import pytest
import redis
from hypothesis import given, settings
from hypothesis import strategies as st

from winnow_core.features.compute import Event, apply_event, impression_features
from winnow_core.features.inmemory import InMemoryStateStore
from winnow_core.features.redis_store import RedisStateStore
from winnow_featurizer import worker
from winnow_featurizer.worker import GROUP, STREAM, Featurizer, parse

pytestmark = pytest.mark.redis

N_ARTICLES = 12
T0 = 1_800_000_000.0


@pytest.fixture
def r(redis_url: str) -> Iterator[redis.Redis]:
    client = redis.Redis.from_url(redis_url, decode_responses=True)
    client.flushdb()
    yield client
    client.flushdb()


def _meta(store: object) -> None:
    aids = list(range(1, N_ARTICLES + 1))
    getattr(store, "put_articles")(  # noqa: B009
        aids,
        [a % 3 for a in aids],
        [a % 5 for a in aids],
        [T0 - 3600.0] * len(aids),
        [8.0] * len(aids),
    )


def _fields(etype: str, uid: str, aid: int, at: float, eid: str | None = None) -> dict[str, str]:
    return {
        "id": eid or str(uuid.uuid4()),
        "type": etype,
        "user_id": uid,
        "article_id": str(aid),
        "at": repr(at),
    }


def _emb() -> np.ndarray:
    rng = np.random.default_rng(0)
    e = rng.normal(size=(N_ARTICLES + 1, 8))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    return e


events_strategy = st.lists(
    st.tuples(
        st.sampled_from(["view", "click", "not_interested"]),
        st.sampled_from(["a", "b", "c"]),
        st.integers(1, N_ARTICLES),
        st.floats(0, 30 * 3600, allow_nan=False),
    ),
    min_size=1,
    max_size=60,
)


@settings(max_examples=25, deadline=None)
@given(events_strategy, st.integers(1, 7))
def test_batches_equal_one_by_one(redis_url: str, events: list, batch: int) -> None:
    r = redis.Redis.from_url(redis_url, decode_responses=True)
    r.flushdb()
    f = Featurizer(r, "t")
    _meta(f.store)
    mem = InMemoryStateStore()
    _meta(mem)
    evs = sorted(events, key=lambda e: e[3])
    parsed = [parse(_fields(t, u, a, T0 + s)) for t, u, a, s in evs]
    for i in range(0, len(parsed), batch):
        f.apply_batch(parsed[i : i + batch])
    for t, u, a, s in evs:
        apply_event(mem, Event(t, u, a, T0 + s))
    now = T0 + 30 * 3600 + 1
    aids = np.arange(1, N_ARTICLES + 1, dtype=np.int64)
    for u in ("a", "b", "c", "nobody"):
        np.testing.assert_array_equal(
            impression_features(f.store, u, aids, now, _emb()),
            impression_features(mem, u, aids, now, _emb()),
        )
    r.flushdb()


def test_redelivered_events_are_not_applied_twice(r: redis.Redis) -> None:
    f = Featurizer(r, "t")
    _meta(f.store)
    evs = [parse(_fields("click", "u", 3, T0, eid="e1")), parse(_fields("view", "u", 4, T0, "e2"))]
    assert f.apply_batch(evs) == 2
    assert f.apply_batch(evs) == 0  # redelivery
    assert f.apply_batch([evs[0], evs[0]]) == 0
    state = RedisStateStore(r).get_user("u")
    assert state is not None and state.n_clicks == 1


def test_stream_consumption_keeps_seen_and_hidden_and_acks(r: redis.Redis) -> None:
    f = Featurizer(r, "c1")
    f.ensure_group()
    f.ensure_group()  # idempotent
    _meta(f.store)
    r.xadd(STREAM, _fields("view", "u", 1, T0))  # pyright: ignore[reportArgumentType]
    r.xadd(STREAM, _fields("click", "u", 2, T0 + 1))  # pyright: ignore[reportArgumentType]
    r.xadd(STREAM, _fields("not_interested", "u", 5, T0 + 2))  # pyright: ignore[reportArgumentType]
    r.xadd(STREAM, {"type": "bogus", "id": "x"})
    r.xadd(STREAM, {"id": "r1", "type": "return", "user_id": "u", "article_id": "", "at": repr(T0)})
    assert f.step(block_ms=10) == 4  # the bogus entry is dropped
    assert set(r.zrange("u:u:seen", 0, -1)) == {"1", "2"}
    assert r.smembers("u:u:hidden") == {"5"}
    pending = r.xpending(STREAM, GROUP)
    assert pending["pending"] == 0


def test_messages_of_a_crashed_consumer_are_claimed(
    r: redis.Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = Featurizer(r, "a"), Featurizer(r, "b")
    a.ensure_group()
    _meta(a.store)
    r.xadd(STREAM, _fields("click", "v", 6, T0))  # pyright: ignore[reportArgumentType]
    got = r.xreadgroup(GROUP, "a", {STREAM: ">"}, count=10)  # a reads, then "crashes"
    assert got
    monkeypatch.setattr(worker, "CLAIM_IDLE_MS", 0)
    assert b.step(block_ms=10) == 1
    state = RedisStateStore(r).get_user("v")
    assert state is not None and list(state.hist_items) == [6]
    assert r.xpending(STREAM, GROUP)["pending"] == 0


def test_malformed_events_are_rejected() -> None:
    with pytest.raises(ValueError):
        parse({"id": "1", "type": "view", "user_id": "u", "article_id": "", "at": "1"})
    with pytest.raises(ValueError):
        parse({"id": "", "type": "click", "user_id": "u", "article_id": "1", "at": "1"})
    with pytest.raises(KeyError):
        parse({"id": "1", "type": "click", "user_id": "u", "article_id": "1"})
