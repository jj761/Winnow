"""The operator commands: the skew check replays real served pages exactly and catches a changed
value, and purge-live removes every live row and all Redis state while keeping configuration."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import psycopg
import pytest
import redis
from psycopg.types.json import Jsonb

from winnow_core.features.compute import Event, apply_event
from winnow_core.features.redis_store import RedisStateStore
from winnow_core.features.spec import STATE_FEATURE_NAMES
from winnow_recsvc.bundle import Bundle
from winnow_recsvc.catalog import Catalog
from winnow_recsvc.config import ServingConfig
from winnow_recsvc.db import NewArticle, insert_articles, load_articles
from winnow_recsvc.ops import LIVE_TABLES, count_live, purge_live
from winnow_recsvc.pipeline import Engine
from winnow_recsvc.skew import PASS_RATE, check, store_result

pytestmark = [pytest.mark.postgres, pytest.mark.redis]

FIX = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "serving"


def _ms(ts: float) -> float:
    """Whole milliseconds, so a time survives a round trip through Postgres exactly."""
    return round(ts * 1000.0) / 1000.0


def _dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=UTC)


@pytest.fixture
def conn(pg_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(pg_url) as c:
        c.execute(
            "TRUNCATE users, articles, feeds, skew_checks, deleted_event_counts "
            "RESTART IDENTITY CASCADE"
        )
        c.commit()
        yield c


@pytest.fixture
def client(redis_url: str) -> Iterator[redis.Redis]:
    r = redis.Redis.from_url(redis_url, decode_responses=True)
    r.flushdb()
    yield r
    r.flushdb()


def _articles(n: int, now: float) -> list[NewArticle]:
    emb = np.load(FIX / "text_emb.npy")[:n]
    rng = np.random.default_rng(1)
    first = [now - float(h) * 3600.0 for h in rng.uniform(1.0, 40.0, n)]
    return [
        NewArticle(
            url=f"https://example.com/s/{i}",
            title=f"Story number {i} " + "word " * (i % 7),
            summary="Summary",
            first_ingested_at=_dt(first[i]),
            expires_at=_dt(first[i] + 72 * 3600.0),
            text_emb=emb[i].astype(np.float16),
        )
        for i in range(n)
    ]


def _engine(conn: psycopg.Connection, client: redis.Redis, now: float) -> Engine:
    bundle = Bundle.load(FIX / "bundle", "fixture", threads=1)
    insert_articles(conn, bundle, _articles(80, now))
    catalog = Catalog(dim=bundle.dim)
    rows = catalog.add(load_articles(conn, bundle))
    engine = Engine(bundle, catalog, client, ServingConfig(feature_log_rate=1.0), seed=0)
    engine.publish_meta(rows)
    engine.rebuild_index(now)
    engine.store.refresh_cache(now)
    engine.store.cache_seconds = 1e9  # simulated time: refreshes are scheduled by the test
    engine.refresh_trending(now)
    return engine


def _serve_and_log(conn: psycopg.Connection, engine: Engine, uid: str, now: float) -> None:
    """One feed page served by the engine and logged the way the API logs it."""
    res = engine.recommend(uid, n=10, now=now)
    assert res.counters_as_of is not None
    rid = str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO feed_requests (id, user_id, mode, as_of, counters_as_of) "
            "VALUES (%s, %s, 'winnow', %s, %s)",
            (rid, uid, _dt(res.as_of), _dt(res.counters_as_of)),
        )
        for it in res.items:
            assert it.features is not None  # logging rate 1.0
            cur.execute(
                "INSERT INTO feed_items (request_id, position, article_id, source, features) "
                "VALUES (%s, %s, %s, %s, %s)",
                (
                    rid,
                    it.position,
                    it.article_id,
                    it.source,
                    Jsonb(dict(zip(STATE_FEATURE_NAMES, it.features, strict=True))),
                ),
            )
    conn.commit()


def _live_traffic(conn: psycopg.Connection, engine: Engine, start: float) -> list[str]:
    """Readers onboard, read and get pages over two hours: every event goes to Postgres and,
    as the featurizer would apply it, to Redis. recsvc's counter copy is refreshed every 4
    minutes, so most pages read counters that lag the events before them."""
    rng = np.random.default_rng(7)
    store = RedisStateStore(engine.r)
    ids = engine.catalog.ids.tolist()
    users = [str(uuid.uuid4()) for _ in range(5)]
    timeline: list[tuple[float, int, str, str, int]] = []  # (ts, order, what, user, article)
    for k, uid in enumerate(users):
        conn.execute("INSERT INTO users (id) VALUES (%s)", (uid,))
        timeline.append((_ms(start + 60.0 * k), 0, "seed", uid, 0))
        for j in range(25):
            ts = _ms(start + float(rng.uniform(600.0, 7000.0)))
            aid = int(rng.choice(ids))
            timeline.append((ts, 1, "view", uid, aid))
            if j % 3 == 0:
                timeline.append((_ms(ts + 2.0), 1, "click", uid, aid))
            if j == 11:
                timeline.append((_ms(ts + 3.0), 1, "not_interested", uid, aid))
        for p in range(3):
            timeline.append((_ms(start + 1800.0 + 2400.0 * p + 37.0 * k), 2, "page", uid, 0))
    timeline += [(start + 240.0 * i, 3, "refresh", "", 0) for i in range(1, 35)]
    conn.commit()
    topics = engine.bundle.categories[:3]
    for ts, _, what, uid, aid in sorted(timeline):
        if what == "seed":
            seeded = engine.onboard(uid, topics, now=ts)
            conn.execute(
                "UPDATE users SET seeded_items = %s, seeded_at = %s WHERE id = %s",
                (seeded, _dt(ts), uid),
            )
            conn.commit()
        elif what == "page":
            _serve_and_log(conn, engine, uid, ts)
        elif what == "refresh":
            engine.store.refresh_cache(ts)
        else:
            conn.execute(
                "INSERT INTO events (id, user_id, article_id, type, at) VALUES (%s, %s, %s, %s, %s)",
                (str(uuid.uuid4()), uid, aid, what, _dt(ts)),
            )
            conn.commit()
            apply_event(store, Event(what, uid, aid, ts))
    return users


def test_skew_check_replays_served_features_exactly(
    conn: psycopg.Connection, client: redis.Redis
) -> None:
    start = _ms(time.time() - 3 * 3600.0)
    engine = _engine(conn, client, start)
    _live_traffic(conn, engine, start)

    report = check(conn, engine.bundle, _dt(start - 60.0))
    assert report.n_pages == 15
    assert report.n_values == 15 * 10 * len(STATE_FEATURE_NAMES)
    assert report.pass_rate == 1.0, dict(report.mismatches)
    assert report.ok

    # One served value that the logs do not support is reported, by name.
    conn.execute(
        """UPDATE feed_items SET features = jsonb_set(features, '{art_ctr_1h}', '0.5')
            WHERE (request_id, position) = (SELECT request_id, position FROM feed_items LIMIT 1)"""
    )
    conn.commit()
    report = check(conn, engine.bundle, _dt(start - 60.0))
    assert report.n_match == report.n_values - 1
    assert dict(report.mismatches) == {"art_ctr_1h": 1}
    assert report.ok == (report.n_match / report.n_values >= PASS_RATE)
    assert report.max_abs_diff > 0.3

    store_result(conn, report)
    row = conn.execute("SELECT n_values, ok, details FROM skew_checks").fetchone()
    assert row is not None
    assert row[0] == report.n_values and row[1] == report.ok
    assert row[2]["mismatches_by_feature"] == {"art_ctr_1h": 1}

    # Replaying the counters to the page's own time instead shows what the cached copy changed.
    stale = conn.execute(
        "SELECT count(*) FROM feed_requests WHERE counters_as_of < as_of"
    ).fetchone()
    assert stale is not None and stale[0] >= 10
    conn.execute("UPDATE feed_requests SET counters_as_of = NULL")
    conn.commit()
    unaware = check(conn, engine.bundle, _dt(start - 60.0))
    assert unaware.n_values - unaware.n_match > 1  # more than the one changed above
    assert set(unaware.mismatches) <= {"art_ctr_1h", "art_ctr_6h", "art_ctr_24h", "art_pop_pct_24h"}


def test_skew_check_with_nothing_logged_passes_and_says_so(
    conn: psycopg.Connection,
) -> None:
    bundle = Bundle.load(FIX / "bundle", "fixture", threads=1)
    report = check(conn, bundle, datetime.now(UTC) - timedelta(hours=24))
    assert report.n_values == 0 and report.pass_rate is None and report.ok
    assert report.details()["note"] == "no logged features in the window"


def test_purge_live_removes_reader_data_and_keeps_configuration(
    conn: psycopg.Connection, client: redis.Redis
) -> None:
    start = _ms(time.time() - 3 * 3600.0)
    conn.execute(
        "INSERT INTO feeds (name, url, enabled, etag, articles_total) "
        "VALUES ('Test', 'https://example.com/rss', true, 'abc', 80)"
    )
    conn.execute("INSERT INTO skew_checks (n_values, ok) VALUES (10, true)")
    conn.commit()
    engine = _engine(conn, client, start)
    users = _live_traffic(conn, engine, start)
    conn.execute(
        "INSERT INTO device_codes (code, user_id, expires_at) VALUES ('ABCD2345', %s, now())",
        (users[0],),
    )
    conn.execute(_KEEP_COUNTS, (users[1],))
    conn.commit()
    before = count_live(conn)
    assert all(before[t] > 0 for t in LIVE_TABLES), before
    assert client.dbsize() > 0

    deleted = purge_live(conn, client)
    assert {t: deleted[t] for t in LIVE_TABLES} == before
    assert all(n == 0 for n in count_live(conn).values())
    assert client.dbsize() == 0
    feed = conn.execute("SELECT enabled, etag, articles_total FROM feeds").fetchone()
    assert feed == (True, None, 0)
    assert conn.execute("SELECT count(*) FROM skew_checks").fetchone() == (1,)


# The API's keepAnonymousCounts (apps/api/src/userdata.ts), run before a reader's events go.
_KEEP_COUNTS = """
    INSERT INTO deleted_event_counts (article_id, type, at, n)
    SELECT article_id, type, at, count(*)::int
      FROM events
     WHERE user_id = %s AND type IN ('view', 'click') AND article_id IS NOT NULL
     GROUP BY 1, 2, 3
    ON CONFLICT (article_id, type, at) DO UPDATE SET n = deleted_event_counts.n + excluded.n
"""


def test_skew_check_counts_the_events_of_deleted_readers(
    conn: psycopg.Connection, client: redis.Redis
) -> None:
    """The Redis counters keep a deleted reader's views and clicks; the replay gets them back
    from the anonymous totals the API stores, so the other readers' pages still match."""
    start = _ms(time.time() - 3 * 3600.0)
    engine = _engine(conn, client, start)
    users = _live_traffic(conn, engine, start)
    gone = users[:2]
    for uid in gone:
        conn.execute(_KEEP_COUNTS, (uid,))
        conn.execute("DELETE FROM users WHERE id = %s", (uid,))
    conn.commit()
    kept = conn.execute("SELECT sum(n) FROM deleted_event_counts").fetchone()
    assert kept is not None and kept[0] > 0

    report = check(conn, engine.bundle, _dt(start - 60.0))
    assert report.n_pages == 9  # the deleted readers' pages went with them
    assert report.pass_rate == 1.0, dict(report.mismatches)
    assert report.ok

    # Without the totals, the counters hold views and clicks the replay cannot explain.
    conn.execute("TRUNCATE deleted_event_counts")
    conn.commit()
    unaware = check(conn, engine.bundle, _dt(start - 60.0))
    assert not unaware.ok
    assert set(unaware.mismatches) <= {"art_ctr_1h", "art_ctr_6h", "art_ctr_24h", "art_pop_pct_24h"}
