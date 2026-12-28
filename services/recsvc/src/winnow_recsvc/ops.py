"""Operator commands for the live system (``winnow-ops``).

* ``winnow-ops skew-check [--hours 24] [--dry-run]``: recompute logged features from the logs
  and compare them with what was served (see ``winnow_recsvc.skew``); stores the result for
  the admin page unless ``--dry-run``. Exits 1 when the check fails.
* ``winnow-ops purge-live [--yes]``: delete everything collected live (readers, their events
  and feed logs, ingested articles, all Redis state), as the privacy notice promises when the
  project ends. Without ``--yes`` it only counts what would go.

Both read ``DATABASE_URL``, ``REDIS_URL``, ``MODEL_VERSION`` and ``WINNOW_MODELS_DIR`` from the
environment or ``.env``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psycopg
import redis
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Children before parents: feed_items references articles without a cascade. The names are
# fixed here, never user input, so they are interpolated into the SQL below.
LIVE_TABLES = (
    "feed_items",
    "feed_requests",
    "events",
    "deleted_event_counts",
    "device_codes",
    "users",
    "article_vectors",
    "articles",
)


class OpsSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = Field(description="Postgres with the API's migrated schema")
    redis_url: str = Field(description="Redis with the live feature state")
    model_version: str = "v1"
    winnow_models_dir: Path = Path("models")


def count_live(conn: psycopg.Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    with conn.cursor() as cur:
        for t in LIVE_TABLES:
            cur.execute(f"SELECT count(*) FROM {t}")
            row = cur.fetchone()
            out[t] = int(row[0]) if row else 0
    return out


def purge_live(conn: psycopg.Connection, client: redis.Redis) -> dict[str, int]:
    """Deletes every live row and flushes the Redis database. Feed definitions, model versions
    and skew-check results (aggregates, no reader data) stay. Returns the rows deleted."""
    deleted: dict[str, int] = {}
    with conn.transaction(), conn.cursor() as cur:
        for t in LIVE_TABLES:
            cur.execute(f"DELETE FROM {t}")
            deleted[t] = cur.rowcount
        # Forget the fetch validators too, so a later ingest starts from scratch.
        cur.execute(
            "UPDATE feeds SET etag = NULL, last_modified = NULL, last_ok_at = NULL, "
            "last_error = NULL, articles_total = 0"
        )
    deleted["redis_keys"] = int(client.dbsize())  # pyright: ignore[reportArgumentType]
    client.flushdb()
    return deleted


def _skew(s: OpsSettings, hours: float, dry_run: bool) -> int:
    from winnow_recsvc.bundle import Bundle
    from winnow_recsvc.skew import PASS_RATE, check, store_result, window_start

    bundle = Bundle.load(s.winnow_models_dir / s.model_version, s.model_version, threads=1)
    with psycopg.connect(s.database_url) as conn:
        report = check(conn, bundle, window_start(hours))
        if not dry_run:
            store_result(conn, report)
    rate = report.pass_rate
    print(f"pages checked: {report.n_pages}, values compared: {report.n_values}")
    if rate is None:
        print("no logged features in the window; nothing to compare")
        return 0
    print(
        f"matching: {rate:.4%} (needs {PASS_RATE:.1%}), largest difference {report.max_abs_diff:.3g}"
    )
    for name, n in report.mismatches.most_common(5):
        print(f"  {name}: {n} mismatches")
    print("PASS" if report.ok else "FAIL")
    return 0 if report.ok else 1


def _purge(s: OpsSettings, yes: bool) -> int:
    client = redis.Redis.from_url(s.redis_url)
    with psycopg.connect(s.database_url) as conn:
        if not yes:
            counts = count_live(conn)
            for t, n in counts.items():
                print(f"  {t}: {n} rows")
            print(f"  redis: {client.dbsize()} keys")
            print("Nothing deleted. Run again with --yes to delete all of the above.")
            return 1
        deleted = purge_live(conn, client)
    for t, n in deleted.items():
        print(f"  deleted {t}: {n}")
    print("Done. Restart recsvc, featurizer and ingest so no copy stays in memory.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="winnow-ops", description="Operator commands for the live system."
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sk = sub.add_parser("skew-check", help="compare served features with the logs")
    sk.add_argument("--hours", type=float, default=24.0, help="look-back window (default 24)")
    sk.add_argument("--dry-run", action="store_true", help="do not store the result")
    pg = sub.add_parser("purge-live", help="delete all live reader data and articles")
    pg.add_argument("--yes", action="store_true", help="really delete")
    args = p.parse_args(argv)
    s = OpsSettings()  # type: ignore[call-arg]
    if args.cmd == "skew-check":
        return _skew(s, args.hours, args.dry_run)
    return _purge(s, args.yes)


def run() -> None:
    sys.exit(main())
