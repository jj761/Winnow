"""Polite feed fetching: conditional GET, a fixed generic User-Agent, a timeout, a size cap."""

from __future__ import annotations

import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

import httpx

MAX_BYTES = 5 * 1024 * 1024
ACCEPT = (
    "application/rss+xml, application/atom+xml, application/xml;q=0.9, text/xml;q=0.9, */*;q=0.5"
)


@dataclass(frozen=True)
class FetchResult:
    status: int  # HTTP status, or 0 when the request failed before a response
    body: bytes | None  # None unless status is 200
    etag: str | None
    last_modified: str | None
    error: str | None = None
    retry_after: float | None = None  # seconds, from a 429/503 Retry-After header
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in (200, 304)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    if value.strip().isdigit():
        return float(value.strip())
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def make_client(user_agent: str, timeout: float = 20.0) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent, "Accept": ACCEPT},
        timeout=httpx.Timeout(timeout, connect=10.0),
        follow_redirects=True,
        max_redirects=5,
    )


def fetch(
    client: httpx.Client, url: str, etag: str | None, last_modified: str | None
) -> FetchResult:
    headers: dict[str, str] = {}
    if etag:
        headers["If-None-Match"] = etag
    if last_modified:
        headers["If-Modified-Since"] = last_modified
    t0 = time.perf_counter()
    try:
        with client.stream("GET", url, headers=headers) as r:
            if r.status_code == 304:
                return FetchResult(304, None, etag, last_modified, seconds=time.perf_counter() - t0)
            if r.status_code != 200:
                return FetchResult(
                    r.status_code,
                    None,
                    etag,
                    last_modified,
                    error=f"HTTP {r.status_code}",
                    retry_after=_retry_after(r.headers.get("Retry-After")),
                    seconds=time.perf_counter() - t0,
                )
            chunks: list[bytes] = []
            size = 0
            for chunk in r.iter_bytes():
                size += len(chunk)
                if size > MAX_BYTES:
                    return FetchResult(
                        0,
                        None,
                        etag,
                        last_modified,
                        error="feed larger than 5 MB",
                        seconds=time.perf_counter() - t0,
                    )
                chunks.append(chunk)
            return FetchResult(
                200,
                b"".join(chunks),
                r.headers.get("ETag"),
                r.headers.get("Last-Modified"),
                seconds=time.perf_counter() - t0,
            )
    except httpx.HTTPError as e:
        return FetchResult(
            0,
            None,
            etag,
            last_modified,
            error=f"{type(e).__name__}: {e}"[:300],
            seconds=time.perf_counter() - t0,
        )
