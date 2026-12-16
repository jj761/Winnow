"""Fixtures shared by every Python test suite: the test Redis and the test Postgres.

Both skip their tests when the server is unreachable, or fail them when
WINNOW_REQUIRE_REDIS / WINNOW_REQUIRE_POSTGRES is 1 (as `winnow check` sets).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


_REDIS_MARKER = "winnow:test-db"


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    """A flushed test Redis database, shared by the session (tests flush it themselves
    between examples). Missing Redis skips the test, or fails it when
    WINNOW_REQUIRE_REDIS=1 (as `winnow check` sets)."""
    import redis
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import TimeoutError as RedisTimeoutError

    url = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15")
    client = redis.Redis.from_url(url)
    try:
        client.ping()
    except (RedisConnectionError, RedisTimeoutError) as e:
        msg = f"Redis not reachable at {url} (start it with `docker compose up -d redis`)"
        if os.environ.get("WINNOW_REQUIRE_REDIS") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
        raise AssertionError from e
    # Never wipe a database that is not ours: the URL may point at another project's
    # Redis on the same port. Ours is either empty or carries the marker key.
    if client.dbsize() and not client.exists(_REDIS_MARKER):
        pytest.fail(
            f"{url} is not empty and has no {_REDIS_MARKER} key; refusing to flush it. "
            "Point REDIS_TEST_URL at Winnow's own Redis."
        )
    client.flushdb()
    yield url
    client.flushdb()
    client.set(_REDIS_MARKER, "1")
    client.close()


def _require(var: str, msg: str) -> None:
    if os.environ.get(var) == "1":
        pytest.fail(msg)
    pytest.skip(msg)


def migration_sql() -> list[str]:
    """The API's Drizzle migrations, in order, split into statements."""
    out: list[str] = []
    for f in sorted((ROOT / "apps" / "api" / "drizzle").glob("*.sql")):
        out += [s.strip() for s in f.read_text(encoding="utf-8").split("--> statement-breakpoint")]
    return [s for s in out if s]


@pytest.fixture(scope="session")
def pg_url() -> Iterator[str]:
    """A test database (its name must end in ``_test``) with the public schema rebuilt from
    the API's migrations for this session."""
    import psycopg

    url = os.environ.get("PG_TEST_URL", "postgres://winnow:winnow@localhost:5432/winnow_test")
    try:
        conn = psycopg.connect(url, connect_timeout=3)
    except psycopg.OperationalError:
        _require(
            "WINNOW_REQUIRE_POSTGRES",
            f"Postgres not reachable at {url} (start it with `docker compose up -d postgres`)",
        )
        raise AssertionError from None
    with conn:
        name = conn.execute("SELECT current_database()").fetchone()
        if name is None or not str(name[0]).endswith("_test"):
            pytest.fail(f"{url} is not a *_test database; refusing to reset it")
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
        for stmt in migration_sql():
            conn.execute(stmt)  # pyright: ignore[reportArgumentType]
    yield url
