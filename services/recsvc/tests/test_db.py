"""recsvc against Postgres with the API's migrations: the columns the Python services use exist,
articles round-trip with their vectors, and a new model version re-embeds stored articles."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import psycopg
import pytest

from winnow_recsvc.bundle import Bundle
from winnow_recsvc.db import NewArticle, insert_articles, load_articles

pytestmark = pytest.mark.postgres

FIX = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "serving"

# Every column the Python services read or write (recsvc, featurizer, ingest and winnow-ops).
USED_COLUMNS = {
    "articles": {
        "id",
        "feed_id",
        "url",
        "url_hash",
        "title",
        "summary",
        "published_at",
        "first_ingested_at",
        "category",
        "subcategory",
        "category_conf",
        "dup_of",
        "expires_at",
    },
    "article_vectors": {"article_id", "model_version", "item_vec", "ranker_vec", "text_emb"},
    "feeds": {"id", "url", "enabled", "etag", "last_modified", "last_ok_at", "last_error"},
    "events": {"id", "user_id", "request_id", "article_id", "type", "at"},
    "feed_items": {"request_id", "position", "article_id", "source", "features"},
    "feed_requests": {"id", "user_id", "at", "as_of", "fallback"},
    "users": {"id", "seeded_items", "seeded_at"},
    "skew_checks": {"n_values", "max_abs_diff", "pass_rate", "ok", "details"},
    "deleted_event_counts": {"article_id", "type", "at", "n"},
    "device_codes": {"code", "user_id"},
}


@pytest.fixture
def conn(pg_url: str):
    with psycopg.connect(pg_url) as c:
        c.execute("TRUNCATE articles, feeds RESTART IDENTITY CASCADE")
        c.commit()
        yield c


def test_columns_used_by_python_services_exist(conn: psycopg.Connection) -> None:
    rows = conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'public'"
    ).fetchall()
    have: dict[str, set[str]] = {}
    for t, c in rows:
        have.setdefault(t, set()).add(c)
    for table, cols in USED_COLUMNS.items():
        assert cols <= have.get(table, set()), f"{table} lacks {cols - have.get(table, set())}"


def _articles(n: int) -> list[NewArticle]:
    emb = np.load(FIX / "text_emb.npy")[:n]
    now = datetime.now(UTC)
    return [
        NewArticle(
            url=f"https://example.com/a/{i}",
            url_hash=f"h{i}",
            title=f"Title {i}",
            summary="Summary",
            first_ingested_at=now - timedelta(hours=i),
            expires_at=now + timedelta(hours=72 - i),
            text_emb=emb[i].astype(np.float16),
        )
        for i in range(n)
    ]


def test_articles_round_trip_with_their_vectors(conn: psycopg.Connection) -> None:
    bundle = Bundle.load(FIX / "bundle", "fixture", threads=1)
    items = _articles(12)
    ids = insert_articles(conn, bundle, items)
    assert len(ids) == 12
    assert insert_articles(conn, bundle, items[:3]) == []  # same URLs: skipped
    rows = load_articles(conn, bundle)
    assert rows.ids.tolist() == ids
    emb = np.stack([a.text_emb for a in items])
    np.testing.assert_array_equal(rows.text_emb, emb)
    cat, sub, _ = bundle.classify(emb)
    np.testing.assert_array_equal(rows.cat, cat)
    tt, rk = bundle.item_vectors(emb, cat, sub)
    np.testing.assert_array_equal(rows.tt_vec, tt)
    np.testing.assert_array_equal(rows.rk_vec, rk)
    some = load_articles(conn, bundle, ids=ids[:2])
    assert some.ids.tolist() == ids[:2]


def test_a_new_model_version_recomputes_stored_vectors(conn: psycopg.Connection) -> None:
    old = Bundle.load(FIX / "bundle", "fixture", threads=1)
    ids = insert_articles(conn, old, _articles(5))
    conn.execute(
        "UPDATE article_vectors SET item_vec = %s", (np.zeros(old.dim, np.float32).tobytes(),)
    )
    conn.commit()
    new = Bundle.load(FIX / "bundle", "fixture-v2", threads=1)
    rows = load_articles(conn, new)
    assert rows.ids.tolist() == ids
    assert np.abs(np.linalg.norm(rows.tt_vec, axis=1) - 1.0).max() < 1e-5  # recomputed
    versions = conn.execute("SELECT DISTINCT model_version FROM article_vectors").fetchall()
    assert versions == [("fixture-v2",)]
