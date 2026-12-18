"""Ingest worker tests: parsing and canonical URLs, polite fetching against a local feed
server, the full fetch -> store -> publish path against the test Postgres and Redis (with the
fixture model bundle and a fake encoder), and parity of the live encoder with the offline one."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from winnow_ingest.fetch import fetch, make_client
from winnow_ingest.parse import (
    DISPLAY_SUMMARY_MAX,
    canonical_url,
    is_english,
    parse_entries,
    strip_html,
)

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "tests" / "fixtures" / "serving" / "bundle"
NOW = datetime.now(UTC).replace(microsecond=0)


# ---------------------------------------------------------------------- feed documents
def rss(items: list[dict[str, str]], title: str = "Test feed") -> bytes:
    def item(i: dict[str, str]) -> str:
        parts = [f"<title>{i['title']}</title>", f"<link>{i['link']}</link>"]
        if "summary" in i:
            parts.append(f"<description><![CDATA[{i['summary']}]]></description>")
        parts.append(
            f"<pubDate>{i.get('date', format_datetime(NOW - timedelta(hours=1)))}</pubDate>"
        )
        return "<item>" + "".join(parts) + "</item>"

    body = "".join(item(i) for i in items)
    return (
        f'<?xml version="1.0"?><rss version="2.0"><channel><title>{title}</title>'
        f"<link>http://example.test/</link><description>d</description>{body}</channel></rss>"
    ).encode()


def atom(entries: list[dict[str, str]]) -> bytes:
    body = "".join(
        f'<entry><title>{e["title"]}</title><link rel="alternate" href="{e["link"]}"/>'
        f"<id>{e['link']}</id><updated>{(NOW - timedelta(hours=2)).isoformat()}</updated>"
        f'<summary type="html">{e.get("summary", "")}</summary></entry>'
        for e in entries
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?><feed xmlns="http://www.w3.org/2005/Atom">'
        f"<title>Atom test</title><id>urn:t</id><updated>{NOW.isoformat()}</updated>{body}</feed>"
    ).encode()


# ---------------------------------------------------------------------- parsing
def test_canonical_url() -> None:
    assert (
        canonical_url("HTTPS://Example.COM:443/a/b?utm_source=x&id=7&fbclid=y#frag")
        == "https://example.com/a/b?id=7"
    )
    assert canonical_url("http://example.com:8080") == "http://example.com:8080/"
    assert canonical_url("http://example.com:80/x") == "http://example.com/x"
    assert canonical_url("https://a.test/x?ref=home&page=2") == "https://a.test/x?page=2"
    assert canonical_url("ftp://example.com/x") is None
    assert canonical_url("/relative/path") is None
    assert canonical_url("javascript:alert(1)") is None


def test_strip_html_and_language() -> None:
    assert (
        strip_html("<p>Hello <b>world</b></p><script>x()</script><p>Again</p>")
        == "Hello world Again"
    )
    assert strip_html("Tom &amp;amp; Jerry &apos;s") == "Tom & Jerry 's"
    assert strip_html(None) == ""
    assert is_english("Markets rally as inflation cools")
    assert not is_english("बंद मोमो स्टॉल से लेकर हेयर सैलून तक")
    assert not is_english("台風13号 影響は長時間続く")
    assert not is_english("12 34")


def test_parse_entries_rules() -> None:
    long = "Long summary sentence. " * 30
    body = rss(
        [
            {
                "title": "Short one",
                "link": "https://news.test/a?utm_medium=rss",
                "summary": "<p>Brief text.</p>",
            },
            {"title": "Long one", "link": "https://news.test/b", "summary": long},
            {
                "title": "Old one",
                "link": "https://news.test/c",
                "date": format_datetime(NOW - timedelta(hours=100)),
            },
            {"title": "हिंदी समाचार शीर्षक", "link": "https://news.test/d"},
            {"title": "", "link": "https://news.test/e"},
            {"title": "Repeat", "link": "https://news.test/a"},
            {
                "title": "Same as summary",
                "link": "https://news.test/f",
                "summary": "Same as summary",
            },
        ]
    )
    entries, skipped = parse_entries(body, NOW)
    by_url = {e.url: e for e in entries}
    assert set(by_url) == {"https://news.test/a", "https://news.test/b", "https://news.test/f"}
    assert by_url["https://news.test/a"].summary == "Brief text."
    # a summary over the display cap is not cut: the card shows the title alone, but the
    # encoder still sees the full text
    assert len(long.strip()) > DISPLAY_SUMMARY_MAX
    assert by_url["https://news.test/b"].summary == ""
    assert "Long summary sentence" in by_url["https://news.test/b"].embed_text
    assert by_url["https://news.test/f"].summary == ""
    assert (
        by_url["https://news.test/a"].url_hash == hashlib.sha1(b"https://news.test/a").hexdigest()
    )
    assert skipped == {"no_link": 0, "no_title": 1, "old": 1, "language": 1, "repeat": 1}


def test_parse_atom() -> None:
    entries, _ = parse_entries(
        atom(
            [
                {
                    "title": "Atom item",
                    "link": "https://atom.test/x",
                    "summary": "&lt;b&gt;Hi&lt;/b&gt; there",
                }
            ]
        ),
        NOW,
    )
    assert [(e.url, e.title, e.summary) for e in entries] == [
        ("https://atom.test/x", "Atom item", "Hi there")
    ]
    assert entries[0].published_at is not None


# ---------------------------------------------------------------------- a local feed server
class FeedServer:
    """Serves ``docs[path]`` with an ETag and honours If-None-Match; ``fail`` paths return 503."""

    def __init__(self) -> None:
        self.docs: dict[str, bytes] = {}
        self.fail: set[str] = set()
        self.requests: list[tuple[str, str | None, str]] = []  # (path, If-None-Match, UA)
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                server.requests.append(
                    (
                        self.path,
                        self.headers.get("If-None-Match"),
                        self.headers.get("User-Agent", ""),
                    )
                )
                if self.path in server.fail:
                    self.send_response(503)
                    self.send_header("Retry-After", "120")
                    self.end_headers()
                    return
                doc = server.docs.get(self.path)
                if doc is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                tag = '"' + hashlib.md5(doc).hexdigest() + '"'
                if self.headers.get("If-None-Match") == tag:
                    self.send_response(304)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/rss+xml")
                self.send_header("ETag", tag)
                self.end_headers()
                self.wfile.write(doc)

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server() -> Iterator[FeedServer]:
    s = FeedServer()
    yield s
    s.close()


def test_conditional_get(server: FeedServer) -> None:
    server.docs["/f.xml"] = rss([{"title": "One", "link": "https://x.test/1"}])
    with make_client("TestAgent/1") as client:
        first = fetch(client, f"{server.base}/f.xml", None, None)
        assert first.status == 200 and first.body and first.etag
        second = fetch(client, f"{server.base}/f.xml", first.etag, first.last_modified)
        assert second.status == 304 and second.ok and second.body is None
        server.fail.add("/f.xml")
        third = fetch(client, f"{server.base}/f.xml", first.etag, None)
        assert third.status == 503 and not third.ok and third.retry_after == 120.0
        missing = fetch(client, f"{server.base}/nope.xml", None, None)
        assert missing.status == 404 and missing.error == "HTTP 404"
    assert server.requests[1][1] == first.etag
    assert all(ua == "TestAgent/1" for *_, ua in server.requests)


# ---------------------------------------------------------------------- the worker
class FakeEncoder:
    """Deterministic unit vectors from a text hash. Texts starting with the same 24
    characters get nearly the same vector, to exercise near-duplicate detection."""

    dim = 384

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            base = np.random.default_rng(int(hashlib.sha1(t[:24].encode()).hexdigest()[:8], 16))
            jitter = np.random.default_rng(int(hashlib.sha1(t.encode()).hexdigest()[:8], 16))
            v = base.standard_normal(self.dim) + 0.05 * jitter.standard_normal(self.dim)
            out[i] = v / np.linalg.norm(v)
        return out


def write_feeds(path: Path, base: str, extra_disabled: bool = True) -> None:
    lines = ["feeds:"]
    feeds = [
        ("Alpha", "/alpha.xml", True),
        ("Beta", "/beta.xml", True),
        ("Broken", "/broken.xml", True),
    ]
    if extra_disabled:
        feeds.append(("Disabled", "/off.xml", False))
    for name, p, ok in feeds:
        lines += [
            f"  - name: {name}",
            f"    url: {base}{p}",
            "    topic_hint: world",
            "    terms_url: ''",
            "    terms_class: permission",
            f"    terms_ok: {'true' if ok else 'false'}",
            "    top_stories: false",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.postgres
@pytest.mark.redis
def test_worker_end_to_end(pg_url: str, redis_url: str, server: FeedServer, tmp_path: Path) -> None:
    import psycopg
    import redis

    from winnow_ingest.worker import NEAR_DUP_COSINE, Ingestor, Settings
    from winnow_recsvc.bundle import Bundle

    r = redis.Redis.from_url(redis_url)
    sub = r.pubsub()
    channel = f"articles:new:test:{time.time_ns()}"
    sub.subscribe(channel)
    sub.get_message(timeout=1)

    story = "Central bank holds rates steady as inflation eases across the region"
    server.docs["/alpha.xml"] = rss(
        [
            {
                "title": story,
                "link": "https://alpha.test/rates?utm_source=rss",
                "summary": "Officials kept the benchmark unchanged.",
            },
            {
                "title": "Local team wins the national championship final",
                "link": "https://alpha.test/sport",
                "summary": "A late goal decided it.",
            },
        ]
    )
    server.docs["/beta.xml"] = rss(
        [
            # the same link as Alpha's (after removing tracking parameters): stored once
            {"title": story, "link": "https://alpha.test/rates", "summary": "Same story."},
            # the same story under another link: a near-duplicate of Alpha's
            {
                "title": story + " (updated)",
                "link": "https://beta.test/rates-story",
                "summary": "Officials kept the benchmark unchanged.",
            },
            {
                "title": "New telescope images reveal a distant galaxy cluster",
                "link": "https://beta.test/space",
            },
        ]
    )
    server.fail.add("/broken.xml")
    feeds_yaml = tmp_path / "feeds.yaml"
    write_feeds(feeds_yaml, server.base)

    clock = [time.time()]
    settings = Settings(
        database_url=pg_url,
        redis_url=redis_url,
        feeds_config=feeds_yaml,
        winnow_models_dir=BUNDLE.parent,
        model_version=BUNDLE.name,
        ingest_interval_seconds=600,
        articles_channel=channel,
        ingest_fetch_workers=1,  # one at a time: Alpha before Beta
    )
    ing = Ingestor(
        settings, Bundle.load(BUNDLE, "fixture"), FakeEncoder(), r, clock=lambda: clock[0]
    )
    try:
        ing.load(spread_seconds=0.0)
        assert len(ing.states) == 3  # "Disabled" (terms_ok false) is never scheduled
        rep = ing.step()
        assert (rep.fetched, rep.failed) == (2, 1)
        assert rep.new == 3 and rep.near_dup == 1
        assert rep.skipped.get("known_url") == 1

        with psycopg.connect(pg_url) as conn:
            rows = conn.execute(
                "SELECT a.id, a.url, a.title, a.summary, a.dup_of, a.category, f.name, v.model_version "
                "FROM articles a JOIN feeds f ON f.id = a.feed_id "
                "JOIN article_vectors v ON v.article_id = a.id ORDER BY a.id"
            ).fetchall()
            feeds = dict(conn.execute("SELECT name, enabled FROM feeds").fetchall())
            health = {
                n: (e, t, err)
                for n, e, t, err in conn.execute(
                    "SELECT name, etag IS NOT NULL, articles_total, last_error FROM feeds"
                ).fetchall()
            }
        urls = {u: (aid, dup, name) for aid, u, _, _, dup, _, name, _ in rows}
        assert set(urls) == {
            "https://alpha.test/rates",
            "https://alpha.test/sport",
            "https://beta.test/rates-story",
            "https://beta.test/space",
        }
        assert urls["https://alpha.test/rates"][2] == "Alpha"
        assert urls["https://beta.test/rates-story"][1] == urls["https://alpha.test/rates"][0]
        assert all(r[5] is not None and r[7] == "fixture" for r in rows)
        assert feeds == {"Alpha": True, "Beta": True, "Broken": True, "Disabled": False}
        assert health["Alpha"][:2] == (True, 2) and health["Beta"][1] == 2
        assert health["Broken"][2] == "HTTP 503"

        published: list[int] = []
        for _ in range(10):
            m = sub.get_message(timeout=0.5)
            if m and m["type"] == "message":
                published += [int(x) for x in m["data"].decode().split(",")]
        originals = sorted(aid for aid, dup, _ in urls.values() if dup is None)
        assert sorted(published) == originals  # near-duplicates are never announced

        # Nothing is due before the interval; the broken feed backs off and honours Retry-After.
        assert ing.step().fetched == 0
        broken = next(st for st in ing.states.values() if st.row.spec.name == "Broken")
        assert broken.failures == 1 and broken.next_due - clock[0] >= 1200 - 1

        # After the interval: unchanged feeds answer 304 and store nothing.
        clock[0] += 700
        server.fail.clear()
        server.docs["/broken.xml"] = rss(
            [{"title": "Recovered feed item headline", "link": "https://broken.test/1"}]
        )
        rep = ing.step()
        assert rep.not_modified == 2 and rep.fetched == 0 and rep.new == 0
        clock[0] += 700
        rep = ing.step()
        assert rep.fetched == 1 and rep.new == 1 and broken.failures == 0

        # A restart reloads the recent window, so a repeat of an old story is still caught.
        ing2 = Ingestor(settings, ing.bundle, FakeEncoder(), None, clock=lambda: clock[0])
        ing2.load(spread_seconds=0.0)
        assert len(ing2.index) == 4
        v = FakeEncoder().encode([story + " - analysis"])[0]
        assert ing2.index.match(v) == urls["https://alpha.test/rates"][0]
        assert float(ing2.index.emb[0] @ v) > NEAR_DUP_COSINE
        ing2.close()
    finally:
        ing.close()
        sub.close()
        r.close()


@pytest.mark.slow
def test_encoder_matches_offline_embeddings() -> None:
    """The live encoder gives the offline embedding of every text to within 1e-5."""
    pytest.importorskip("sentence_transformers")
    from winnow_core.text import article_text
    from winnow_ingest.encoder import SentenceEncoder
    from winnow_ml.data.embed import encode_texts, get_encoder, load_model

    bundle = ROOT / "models" / "v1"
    if not (bundle / "text_encoder.json").exists():
        pytest.skip("models/v1 is not exported on this machine")
    texts = [
        article_text("Markets rally as inflation cools", "Stocks rose for a third day."),
        article_text("Scientists map a distant galaxy cluster", ""),
        article_text(
            "Café owners face higher costs", "Prices for coffee beans climbed again — up 12%."
        ),
    ] * 4
    live = SentenceEncoder.for_bundle(bundle).encode(texts)
    offline = encode_texts(load_model(get_encoder()), texts)
    assert np.abs(live - offline).max() < 1e-5
    assert np.array_equal(live.astype(np.float16), offline.astype(np.float16))


def test_feed_config_validation(tmp_path: Path) -> None:
    from winnow_ingest.feeds import load_feeds

    good = "feeds:\n  - name: A\n    url: https://a.test/f\n    topic_hint: world\n    terms_class: open\n    terms_ok: true\n"
    p = tmp_path / "f.yaml"
    p.write_text(good, encoding="utf-8")
    assert load_feeds(p)[0].terms_ok is True
    for bad, msg in [
        (good.replace("name: A", "name: Off"), "name must be a string"),
        (good.replace("world", "weather"), "unknown topic_hint"),
        (good.replace("terms_class: open", "terms_class: maybe"), "unknown terms_class"),
        (good.replace("terms_ok: true", "terms_ok: 'yes'"), "terms_ok must be"),
        (good.replace("https://a.test/f", "ftp://a.test/f"), "url must be http"),
        (good + good.split("feeds:\n")[1], "duplicate url"),
    ]:
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            load_feeds(p)


def test_repository_feed_list_is_valid() -> None:
    from winnow_ingest.feeds import load_feeds

    feeds = load_feeds(ROOT / "config" / "feeds.yaml")
    assert len(feeds) >= 20
    assert all(f.url.startswith("https://") or f.url.startswith("http://") for f in feeds)
