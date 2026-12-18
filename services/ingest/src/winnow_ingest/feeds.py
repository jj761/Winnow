"""``config/feeds.yaml`` and its mirror in the ``feeds`` table."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import psycopg
import yaml

TOPICS = ("world", "india", "business", "tech", "science", "sports", "entertainment", "health")
TERMS_CLASSES = ("permission", "open", "personal", "unverified")


@dataclass(frozen=True)
class FeedSpec:
    name: str
    url: str
    topic_hint: str
    terms_url: str
    terms_class: str
    terms_ok: bool
    top_stories: bool


@dataclass
class FeedRow:
    id: int
    spec: FeedSpec
    etag: str | None
    last_modified: str | None


def load_feeds(path: Path) -> list[FeedSpec]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    specs: list[FeedSpec] = []
    seen: set[str] = set()
    for i, f in enumerate(raw["feeds"]):
        for key in ("name", "url", "topic_hint", "terms_class"):
            if not isinstance(f.get(key), str):  # YAML reads a bare Off/No/Yes as a boolean
                raise ValueError(f"feed {i}: {key} must be a string (quote it), got {f.get(key)!r}")
        if not isinstance(f.get("terms_ok"), bool):
            raise ValueError(f"feed {i} ({f['name']}): terms_ok must be true or false")
        spec = FeedSpec(
            name=str(f["name"]),
            url=str(f["url"]),
            topic_hint=str(f["topic_hint"]),
            terms_url=str(f.get("terms_url") or ""),
            terms_class=str(f["terms_class"]),
            terms_ok=bool(f["terms_ok"]),
            top_stories=bool(f.get("top_stories", False)),
        )
        if spec.topic_hint not in TOPICS:
            raise ValueError(f"feed {i} ({spec.name}): unknown topic_hint {spec.topic_hint!r}")
        if spec.terms_class not in TERMS_CLASSES:
            raise ValueError(f"feed {i} ({spec.name}): unknown terms_class {spec.terms_class!r}")
        if not spec.url.startswith(("http://", "https://")):
            raise ValueError(f"feed {i} ({spec.name}): url must be http(s)")
        if spec.url in seen:
            raise ValueError(f"feed {i} ({spec.name}): duplicate url {spec.url}")
        seen.add(spec.url)
        specs.append(spec)
    return specs


def sync_feeds(conn: psycopg.Connection, specs: list[FeedSpec]) -> list[FeedRow]:
    """Upsert every configured feed (``enabled`` = ``terms_ok``) and disable feeds that left the
    config. Returns the enabled feeds with their stored conditional-GET validators."""
    rows: list[FeedRow] = []
    with conn.cursor() as cur:
        for s in specs:
            cur.execute(
                """INSERT INTO feeds (name, url, topic_hint, terms_url, enabled, top_stories)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (url) DO UPDATE SET name = EXCLUDED.name,
                       topic_hint = EXCLUDED.topic_hint, terms_url = EXCLUDED.terms_url,
                       enabled = EXCLUDED.enabled, top_stories = EXCLUDED.top_stories
                   RETURNING id, etag, last_modified""",
                (s.name, s.url, s.topic_hint, s.terms_url or None, s.terms_ok, s.top_stories),
            )
            row = cur.fetchone()
            assert row is not None
            if s.terms_ok:
                rows.append(FeedRow(int(row[0]), s, row[1], row[2]))
        cur.execute(
            "UPDATE feeds SET enabled = false WHERE enabled AND NOT (url = ANY(%s))",
            ([s.url for s in specs],),
        )
    conn.commit()
    return rows


def record_fetch(
    conn: psycopg.Connection,
    feed_id: int,
    *,
    ok: bool,
    etag: str | None,
    last_modified: str | None,
    error: str | None,
    new_articles: int,
) -> None:
    with conn.cursor() as cur:
        if ok:
            cur.execute(
                """UPDATE feeds SET etag = %s, last_modified = %s, last_ok_at = now(),
                       last_error = NULL, articles_total = articles_total + %s WHERE id = %s""",
                (etag, last_modified, new_articles, feed_id),
            )
        else:
            cur.execute("UPDATE feeds SET last_error = %s WHERE id = %s", (error, feed_id))
    conn.commit()
