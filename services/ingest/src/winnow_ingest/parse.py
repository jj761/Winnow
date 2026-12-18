"""Turn a fetched RSS/Atom document into clean article entries.

Only what a feed publishes is used: title, summary, link and dates. Article pages are never
fetched. The summary that is stored and shown is the feed's own text with HTML removed, kept
only when it is at most ``DISPLAY_SUMMARY_MAX`` characters; a longer one is not cut (several
publishers' terms forbid altering feed text), so the card shows the title alone. The text that
is embedded uses the full summary, normalized exactly as offline (``winnow_core.text``).
"""

from __future__ import annotations

import calendar
import hashlib
import html
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser

from winnow_core.text import article_text

DISPLAY_SUMMARY_MAX = 300
# Query parameters that only track where a click came from. Anything else is kept, since some
# sites put the article id in the query string.
_TRACKING = re.compile(
    r"^(utm_.*|fbclid|gclid|dclid|mc_cid|mc_eid|ref|ref_src|ocid|cmpid|smid|at_medium|"
    r"at_campaign|at_custom\d*|ns_.*|itm_.*|taid|cmp|_ga|_gl)$",
    re.IGNORECASE,
)
_WS = re.compile(r"\s+")
_ENTITY = re.compile(r"&(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")


def canonical_url(url: str) -> str | None:
    """http(s) URL with a lowercase scheme and host, no default port, no fragment and no
    tracking parameters. None for anything that is not an absolute http(s) URL."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return None
    host = parts.hostname.lower()
    try:
        port = parts.port
    except ValueError:
        return None
    if (
        port is not None
        and not (scheme == "http" and port == 80)
        and not (scheme == "https" and port == 443)
    ):
        host = f"{host}:{port}"
    query = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k)
    ]
    return urlunsplit((scheme, host, parts.path or "/", urlencode(query), ""))


def url_hash(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()


class _TextExtractor(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "iframe", "svg"})
    _BLOCK = frozenset({"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr", "blockquote"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag in self._BLOCK:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def strip_html(text: str | None) -> str:
    """Visible text of an HTML fragment, entities decoded (also double-encoded ones, which some
    feeds send), whitespace collapsed."""
    if not text:
        return ""
    p = _TextExtractor()
    p.feed(text)
    p.close()
    out = "".join(p.parts)
    for _ in range(2):
        if not _ENTITY.search(out):
            break
        out = html.unescape(out)
    return _WS.sub(" ", out).strip()


def is_english(text: str) -> bool:
    """True when nearly all letters are Latin script. The encoder and classifier only know
    English; this drops entries in Devanagari, CJK, Cyrillic and so on that appear in a few
    mostly-English feeds."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 3:
        return False
    latin = sum(1 for c in letters if c <= "ɏ")
    return latin / len(letters) >= 0.9


@dataclass(frozen=True)
class Entry:
    url: str
    url_hash: str
    title: str
    summary: str  # stored and shown: the feed's summary if short enough, else ""
    embed_text: str  # what the encoder sees: normalized title + full summary
    published_at: datetime | None


def _when(e: Any) -> datetime | None:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        t = e.get(key)
        if t:
            try:
                return datetime.fromtimestamp(calendar.timegm(t), tz=UTC)
            except (OverflowError, ValueError, TypeError):
                continue
    return None


def _link(e: Any) -> str | None:
    link = e.get("link")
    if not link:
        for alt in e.get("links") or []:
            if alt.get("rel", "alternate") == "alternate" and alt.get("href"):
                link = alt["href"]
                break
    if not link and str(e.get("id", "")).startswith(("http://", "https://")):
        link = e["id"]
    return canonical_url(link) if link else None


def parse_entries(
    body: bytes, now: datetime, max_age_hours: float = 72.0
) -> tuple[list[Entry], dict[str, int]]:
    """Entries of a feed document, plus counts of the ones skipped and why. Entries published
    more than ``max_age_hours`` ago are skipped: they would enter the pool as new."""
    parsed = feedparser.parse(body)
    skipped = {"no_link": 0, "no_title": 0, "old": 0, "language": 0, "repeat": 0}
    out: list[Entry] = []
    seen: set[str] = set()
    oldest = now - timedelta(hours=max_age_hours)
    for e in parsed.entries:
        url = _link(e)
        if url is None:
            skipped["no_link"] += 1
            continue
        title = strip_html(e.get("title"))
        if not title:
            skipped["no_title"] += 1
            continue
        if url in seen:
            skipped["repeat"] += 1
            continue
        summary = strip_html(e.get("summary") or e.get("description"))
        if summary == title:
            summary = ""
        published = _when(e)
        if published is not None and published > now + timedelta(hours=1):
            published = None  # a date in the future is a feed error, not information
        if published is not None and published < oldest:
            skipped["old"] += 1
            continue
        if not is_english(f"{title} {summary}"):
            skipped["language"] += 1
            continue
        seen.add(url)
        out.append(
            Entry(
                url=url,
                url_hash=url_hash(url),
                title=title,
                summary=summary if len(summary) <= DISPLAY_SUMMARY_MAX else "",
                embed_text=article_text(title, summary),
                published_at=published,
            )
        )
    return out, skipped
