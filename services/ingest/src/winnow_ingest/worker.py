"""The ingest worker: fetch enabled feeds on a schedule and turn new entries into articles.

For each feed, every ``interval`` seconds (with jitter):

1. conditional GET (``fetch``), with exponential backoff after failures;
2. parse and clean the entries (``parse``), dropping old, non-English and repeated ones;
3. drop URLs already stored;
4. embed ``title + summary`` with the pinned encoder;
5. link near-duplicates (text cosine > ``NEAR_DUP_COSINE`` with an article from the last 72 h)
   to the earlier story through ``dup_of``: they are stored but never recommended;
6. classify, compute both item-tower vectors and insert (``winnow_recsvc.db.insert_articles``);
7. publish the new ids on ``articles:new`` so recsvc adds them to its index.

Fetches run in a thread pool (network-bound); parsing, embedding and inserting run in the main
thread, one feed result at a time.
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
import random
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import psycopg
import redis
from numpy.typing import NDArray
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from winnow_ingest.encoder import Encoder
from winnow_ingest.feeds import FeedRow, load_feeds, record_fetch, sync_feeds
from winnow_ingest.fetch import FetchResult, fetch, make_client
from winnow_ingest.parse import Entry, parse_entries
from winnow_recsvc.bundle import Bundle
from winnow_recsvc.config import repo_root
from winnow_recsvc.db import NewArticle, insert_articles

log = logging.getLogger("ingest")

NEAR_DUP_COSINE = 0.92
ACTIVE_HOURS = 72.0
MAX_BACKOFF_SECONDS = 6 * 3600.0

FETCHES = Counter("ingest_fetches_total", "Feed fetches by result", ["result"])
ARTICLES = Counter("ingest_articles_total", "New articles stored", ["kind"])  # original | near_dup
SKIPPED = Counter("ingest_entries_skipped_total", "Feed entries not stored", ["reason"])
FETCH_SECONDS = Histogram("ingest_fetch_seconds", "Feed fetch time")
PROCESS_SECONDS = Histogram("ingest_process_seconds", "Parse, embed and insert time per feed")
FEEDS_ENABLED = Gauge("ingest_feeds_enabled", "Feeds with terms_ok")
FEEDS_FAILING = Gauge("ingest_feeds_failing", "Enabled feeds whose last fetch failed")
INDEXED = Gauge("ingest_recent_articles", "Original articles in the near-duplicate window")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(description="Postgres with the API's migrated schema")
    redis_url: str = Field(description="Redis; new article ids are published on articles:new")
    model_version: str = "v1"
    winnow_models_dir: Path = Path("models")
    feeds_config: Path = Field(default_factory=lambda: repo_root() / "config" / "feeds.yaml")
    ingest_interval_seconds: float = 600.0
    ingest_fetch_workers: int = 8
    ingest_user_agent: str = "WinnowNewsReader/0.1 (non-commercial research project)"
    ingest_metrics_port: int = 8002
    # First fetches after a start are spread over this many seconds, so a restart does not hit
    # every site at once. The integration stack sets it near zero.
    ingest_start_spread_seconds: float = 60.0
    # Redis pub/sub channels are shared by every database of a server, so tests use their own.
    articles_channel: str = "articles:new"


class NearDupIndex:
    """Text embeddings of the original (non-duplicate) articles first ingested in the last
    ``ACTIVE_HOURS``. Rows are L2-normalized, so the dot product is the cosine."""

    def __init__(self, dim: int) -> None:
        self.ids = np.zeros(0, dtype=np.int64)
        self.ts = np.zeros(0, dtype=np.float64)
        self.emb = np.zeros((0, dim), dtype=np.float32)

    def add(self, ids: list[int], emb: NDArray[np.float32], ts: float | list[float]) -> None:
        if not ids:
            return
        self.ids = np.concatenate([self.ids, np.asarray(ids, dtype=np.int64)])
        self.ts = np.concatenate(
            [self.ts, np.broadcast_to(np.asarray(ts, dtype=np.float64), (len(ids),))]
        )
        self.emb = np.concatenate([self.emb, emb.astype(np.float32)])

    def prune(self, now: float) -> None:
        keep = self.ts > now - ACTIVE_HOURS * 3600.0
        if not keep.all():
            self.ids, self.ts, self.emb = self.ids[keep], self.ts[keep], self.emb[keep]

    def match(self, v: NDArray[np.float32]) -> int | None:
        if len(self.ids) == 0:
            return None
        sims = self.emb @ v
        j = int(np.argmax(sims))
        return int(self.ids[j]) if sims[j] > NEAR_DUP_COSINE else None

    def __len__(self) -> int:
        return len(self.ids)


def load_recent(conn: psycopg.Connection, index: NearDupIndex, now: datetime) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """SELECT a.id, a.first_ingested_at, v.text_emb FROM articles a
               JOIN article_vectors v ON v.article_id = a.id
               WHERE a.dup_of IS NULL AND a.first_ingested_at > %s ORDER BY a.id""",
            (now - timedelta(hours=ACTIVE_HOURS),),
        )
        rows = cur.fetchall()
    if rows:
        emb = np.stack([np.frombuffer(r[2], dtype=np.float16) for r in rows]).astype(np.float32)
        index.add([int(r[0]) for r in rows], emb, [r[1].timestamp() for r in rows])


@dataclass
class FeedState:
    row: FeedRow
    next_due: float
    failures: int = 0
    last_ok: bool = True


@dataclass
class StepReport:
    fetched: int = 0
    failed: int = 0
    not_modified: int = 0
    new: int = 0
    near_dup: int = 0
    skipped: dict[str, int] = field(default_factory=dict)


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        bundle: Bundle,
        encoder: Encoder,
        redis_client: redis.Redis | None,
        clock: Callable[[], float] = time.time,
        rng: random.Random | None = None,
    ) -> None:
        self.s = settings
        self.bundle = bundle
        self.encoder = encoder
        self.redis = redis_client
        self.clock = clock
        self.rng = rng or random.Random()
        self.conn = psycopg.connect(settings.database_url)
        self.client = make_client(settings.ingest_user_agent)
        self.index = NearDupIndex(encoder.dim)
        self.states: dict[int, FeedState] = {}

    def close(self) -> None:
        self.client.close()
        self.conn.close()

    # ------------------------------------------------------------------ setup
    def load(self, spread_seconds: float = 60.0) -> None:
        """Sync the feed table with the config and load the recent-article window. First fetches
        are spread over ``spread_seconds`` so a restart does not hit every site at once."""
        now = self.clock()
        rows = sync_feeds(self.conn, load_feeds(self.s.feeds_config))
        old = self.states
        self.states = {}
        for r in rows:
            prev = old.get(r.id)
            self.states[r.id] = (
                prev if prev else FeedState(r, now + self.rng.uniform(0, spread_seconds))
            )
            self.states[r.id].row = r
        FEEDS_ENABLED.set(len(rows))
        if not old:
            load_recent(self.conn, self.index, datetime.fromtimestamp(now, tz=UTC))
            INDEXED.set(len(self.index))

    # ------------------------------------------------------------------ scheduling
    def _reschedule(self, st: FeedState, res: FetchResult, now: float) -> None:
        interval = self.s.ingest_interval_seconds
        if res.ok:
            st.failures, st.last_ok = 0, True
            st.next_due = now + interval * self.rng.uniform(0.9, 1.1)
        else:
            st.failures += 1
            st.last_ok = False
            wait = min(interval * 2.0**st.failures, MAX_BACKOFF_SECONDS)
            if res.retry_after is not None:
                wait = max(wait, min(res.retry_after, MAX_BACKOFF_SECONDS))
            st.next_due = now + wait

    def due(self, now: float) -> list[FeedState]:
        return [st for st in self.states.values() if st.next_due <= now]

    # ------------------------------------------------------------------ one round
    def step(self) -> StepReport:
        """Fetch every due feed and store what is new."""
        report = StepReport()
        due = self.due(self.clock())
        if not due:
            return report
        with cf.ThreadPoolExecutor(max(1, self.s.ingest_fetch_workers)) as pool:
            futures = {
                pool.submit(
                    fetch, self.client, st.row.spec.url, st.row.etag, st.row.last_modified
                ): st
                for st in due
            }
            for fut in cf.as_completed(futures):
                st = futures[fut]
                res = fut.result()
                FETCH_SECONDS.observe(res.seconds)
                self._handle(st, res, report)
        FEEDS_FAILING.set(sum(not st.last_ok for st in self.states.values()))
        self.index.prune(self.clock())
        INDEXED.set(len(self.index))
        return report

    def _handle(self, st: FeedState, res: FetchResult, report: StepReport) -> None:
        now = self.clock()
        self._reschedule(st, res, now)
        if not res.ok:
            report.failed += 1
            FETCHES.labels("error").inc()
            log.warning(
                "feed %s failed (%s), retry in %.0f s",
                st.row.spec.name,
                res.error,
                st.next_due - now,
            )
            record_fetch(
                self.conn,
                st.row.id,
                ok=False,
                etag=None,
                last_modified=None,
                error=res.error,
                new_articles=0,
            )
            return
        if res.status == 304 or res.body is None:
            report.not_modified += 1
            FETCHES.labels("not_modified").inc()
            record_fetch(
                self.conn,
                st.row.id,
                ok=True,
                etag=res.etag,
                last_modified=res.last_modified,
                error=None,
                new_articles=0,
            )
            return
        report.fetched += 1
        FETCHES.labels("ok").inc()
        t0 = time.perf_counter()
        try:
            entries, skipped = parse_entries(
                res.body, datetime.fromtimestamp(now, tz=UTC), ACTIVE_HOURS
            )
            new, near = self._store(st.row, entries, skipped, now)
        except Exception as e:  # one bad feed must not stop the others
            self.conn.rollback()
            log.exception("feed %s: processing failed", st.row.spec.name)
            record_fetch(
                self.conn,
                st.row.id,
                ok=False,
                etag=None,
                last_modified=None,
                error=f"processing: {type(e).__name__}: {e}"[:300],
                new_articles=0,
            )
            st.last_ok = False
            return
        PROCESS_SECONDS.observe(time.perf_counter() - t0)
        for k, v in skipped.items():
            if v:
                SKIPPED.labels(k).inc(v)
                report.skipped[k] = report.skipped.get(k, 0) + v
        report.new += new
        report.near_dup += near
        # the validators are stored only after the entries are, so a crash refetches them
        st.row.etag, st.row.last_modified = res.etag, res.last_modified
        record_fetch(
            self.conn,
            st.row.id,
            ok=True,
            etag=res.etag,
            last_modified=res.last_modified,
            error=None,
            new_articles=new + near,
        )

    def _store(
        self, feed: FeedRow, entries: list[Entry], skipped: dict[str, int], now: float
    ) -> tuple[int, int]:
        if not entries:
            return 0, 0
        with self.conn.cursor() as cur:
            cur.execute("SELECT url FROM articles WHERE url = ANY(%s)", ([e.url for e in entries],))
            known = {r[0] for r in cur.fetchall()}
        fresh = [e for e in entries if e.url not in known]
        skipped["known_url"] = skipped.get("known_url", 0) + len(entries) - len(fresh)
        if not fresh:
            return 0, 0
        emb = self.encoder.encode([e.embed_text for e in fresh])
        at = datetime.fromtimestamp(now, tz=UTC)

        def article(e: Entry, v: NDArray[np.float32], dup_of: int | None) -> NewArticle:
            return NewArticle(
                url=e.url,
                url_hash=e.url_hash,
                title=e.title,
                summary=e.summary,
                published_at=e.published_at,
                first_ingested_at=at,
                expires_at=at + timedelta(hours=ACTIVE_HOURS),
                text_emb=v.astype(np.float16),
                feed_id=feed.id,
                dup_of=dup_of,
            )

        # Originals first (each compared with the window and with the originals before it in
        # this batch), then the near-duplicates, which need their original's id.
        originals: list[int] = []
        dups: list[tuple[int, int | None, int]] = []  # (entry index, stored id, or batch index)
        batch = NearDupIndex(self.encoder.dim)
        stored_v16 = emb.astype(np.float16).astype(np.float32)  # compare what is stored
        for i in range(len(fresh)):
            v = stored_v16[i]
            hit = self.index.match(v)
            if hit is not None:
                dups.append((i, hit, -1))
                continue
            j = batch.match(v)
            if j is not None:
                dups.append((i, None, j))
                continue
            batch.add([len(originals)], v[None, :], now)
            originals.append(i)
        ids = insert_articles(
            self.conn, self.bundle, [article(fresh[i], emb[i], None) for i in originals]
        )
        id_of: dict[int, int] = {}
        if ids:
            with self.conn.cursor() as cur:
                cur.execute(
                    "SELECT url, id FROM articles WHERE url = ANY(%s)",
                    ([fresh[i].url for i in originals],),
                )
                by_url = dict(cur.fetchall())
            for k, i in enumerate(originals):
                if fresh[i].url in by_url:
                    id_of[k] = int(by_url[fresh[i].url])
            self.index.add(
                [id_of[k] for k in sorted(id_of)],
                stored_v16[[originals[k] for k in sorted(id_of)]],
                now,
            )
        dup_items = []
        for i, hit, j in dups:
            target = hit if hit is not None else id_of.get(j)
            dup_items.append(article(fresh[i], emb[i], target))
        dup_ids = insert_articles(self.conn, self.bundle, dup_items)
        ARTICLES.labels("original").inc(len(ids))
        ARTICLES.labels("near_dup").inc(len(dup_ids))
        if self.redis is not None and ids:
            self.redis.publish(self.s.articles_channel, ",".join(str(i) for i in ids))
        if ids or dup_ids:
            log.info("feed %s: %d new, %d near-duplicates", feed.spec.name, len(ids), len(dup_ids))
        return len(ids), len(dup_ids)


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = Settings()  # type: ignore[call-arg]
    from winnow_ingest.encoder import SentenceEncoder

    bundle_dir = s.winnow_models_dir / s.model_version
    bundle = Bundle.load(bundle_dir, s.model_version, threads=2)
    encoder = SentenceEncoder.for_bundle(bundle_dir)
    ing = Ingestor(s, bundle, encoder, redis.Redis.from_url(s.redis_url))
    ing.load(spread_seconds=s.ingest_start_spread_seconds)
    start_http_server(s.ingest_metrics_port)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    log.info("ingest: %d feeds enabled, %d recent articles", len(ing.states), len(ing.index))
    last_reload = time.time()
    while not stop.is_set():
        r = ing.step()
        if r.fetched or r.failed:
            log.info(
                "round: %d fetched, %d not modified, %d failed, %d new, %d near-duplicates",
                r.fetched,
                r.not_modified,
                r.failed,
                r.new,
                r.near_dup,
            )
        if time.time() - last_reload > 600:  # pick up feeds.yaml edits
            ing.load()
            last_reload = time.time()
        nxt = min((st.next_due for st in ing.states.values()), default=time.time() + 60)
        stop.wait(max(1.0, min(30.0, nxt - time.time())))
    ing.close()


if __name__ == "__main__":
    run()
