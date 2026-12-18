"""The in-memory article catalog and the HNSW index over the active articles.

The catalog holds every article from the last ``catalog_days`` (so histories still resolve after
articles leave the feed); the index holds only the *active* ones: younger than
``active_hours``, not expired and not a near-duplicate of another article.

Arrays are indexed by catalog row; ``row_of`` maps article ids to rows. Text embeddings are also
kept in an array indexed directly by article id (``emb_by_aid``), which is what the shared
feature code expects.

A catalog that requests are reading is never modified: ``extended`` returns a new catalog with
the extra rows (rows only ever append, so every row number keeps its meaning), and the engine
swaps it in with one assignment. Modifying the arrays in place let a reader see some arrays
already grown and others not.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import faiss
import numpy as np
from numpy.typing import NDArray

from winnow_core.text import normalize

TEXT_DIM = 384


@dataclass
class ArticleRows:
    """A batch of articles to add (all arrays aligned)."""

    ids: NDArray[np.int64]
    titles: list[str]
    summaries: list[str]
    urls: list[str]
    cat: NDArray[np.int64]
    sub: NDArray[np.int64]
    first_seen: NDArray[np.float64]  # epoch seconds
    expires: NDArray[np.float64]  # epoch seconds
    dup_of: NDArray[np.int64]  # -1 if not a duplicate
    text_emb: NDArray[np.float16]  # (n, 384)
    tt_vec: NDArray[np.float32]  # (n, dim)
    rk_vec: NDArray[np.float32]  # (n, dim)


def title_length(title: str) -> float:
    return float(len(normalize(title or "").split()))


@dataclass
class Catalog:
    dim: int
    ids: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    titles: list[str] = field(default_factory=lambda: [])
    summaries: list[str] = field(default_factory=lambda: [])
    urls: list[str] = field(default_factory=lambda: [])
    cat: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    sub: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    first_seen: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    expires: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    dup_of: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    title_len: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    text_emb: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((0, TEXT_DIM), dtype=np.float32)
    )
    tt_vec: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    rk_vec: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    row_of: dict[int, int] = field(default_factory=lambda: {})
    emb_by_aid: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((1, TEXT_DIM), dtype=np.float32)
    )
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, a: ArticleRows) -> NDArray[np.int64]:
        """Add articles not already present, in place; returns the rows of the new ones. Only for
        a catalog no other thread can see yet (while it is being built)."""
        new, rows = self.extended(a)
        with self.lock:
            for f in _FIELDS:
                setattr(self, f, getattr(new, f))
        return rows

    def extended(self, a: ArticleRows) -> tuple[Catalog, NDArray[np.int64]]:
        """A new catalog with the articles not already present appended, and their rows. This
        catalog is left unchanged."""
        with self.lock:
            new = np.array([int(i) not in self.row_of for i in a.ids.tolist()], dtype=bool)
            if not new.any():
                return self, np.zeros(0, dtype=np.int64)
            sel = np.flatnonzero(new)
            start = len(self.ids)
            emb = np.asarray(a.text_emb[sel], dtype=np.float32)
            tt = a.tt_vec[sel].astype(np.float32)
            rk = a.rk_vec[sel].astype(np.float32)
            row_of = dict(self.row_of)
            for k, aid in enumerate(a.ids[sel].tolist()):
                row_of[int(aid)] = start + k
            top = int(a.ids[sel].max())
            by_aid = np.zeros((max(top + 1, len(self.emb_by_aid)), TEXT_DIM), np.float32)
            by_aid[: len(self.emb_by_aid)] = self.emb_by_aid
            by_aid[a.ids[sel]] = emb
            out = Catalog(
                dim=self.dim,
                ids=np.concatenate([self.ids, a.ids[sel]]),
                titles=self.titles + [a.titles[i] for i in sel],
                summaries=self.summaries + [a.summaries[i] for i in sel],
                urls=self.urls + [a.urls[i] for i in sel],
                cat=np.concatenate([self.cat, a.cat[sel]]),
                sub=np.concatenate([self.sub, a.sub[sel]]),
                first_seen=np.concatenate([self.first_seen, a.first_seen[sel]]),
                expires=np.concatenate([self.expires, a.expires[sel]]),
                dup_of=np.concatenate([self.dup_of, a.dup_of[sel]]),
                title_len=np.concatenate(
                    [self.title_len, np.array([title_length(a.titles[i]) for i in sel])]
                ),
                text_emb=np.concatenate([self.text_emb, emb]),
                tt_vec=tt if len(self.tt_vec) == 0 else np.concatenate([self.tt_vec, tt]),
                rk_vec=rk if len(self.rk_vec) == 0 else np.concatenate([self.rk_vec, rk]),
                row_of=row_of,
                emb_by_aid=by_aid,
            )
            return out, np.arange(start, start + len(sel), dtype=np.int64)

    def rows(self, aids: NDArray[np.integer] | list[int]) -> NDArray[np.int64]:
        """Rows of the given article ids (-1 for unknown ids)."""
        return np.array([self.row_of.get(int(a), -1) for a in aids], dtype=np.int64)

    def active_rows(self, now: float, active_hours: float) -> NDArray[np.int64]:
        ok = (
            (self.first_seen > now - active_hours * 3600.0)
            & (self.expires > now)
            & (self.dup_of < 0)
        )
        return np.flatnonzero(ok).astype(np.int64)

    def newest(self, rows: NDArray[np.int64], k: int) -> NDArray[np.int64]:
        order = np.argsort(-self.first_seen[rows], kind="stable")
        return rows[order[:k]]


_FIELDS = (
    *("ids", "titles", "summaries", "urls", "cat", "sub", "first_seen", "expires", "dup_of"),
    *("title_len", "text_emb", "tt_vec", "rk_vec", "row_of", "emb_by_aid"),
)


class AnnIndex:
    """HNSW (inner product on unit vectors) over a subset of catalog rows. New active
    articles are added in place; removals happen at the periodic rebuild."""

    def __init__(self, dim: int, m: int, ef_construction: int, ef_search: int) -> None:
        self.dim, self.m = dim, m
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.index = self._empty()
        self.rows = np.zeros(0, dtype=np.int64)
        self.lock = threading.Lock()

    def _empty(self) -> faiss.IndexHNSWFlat:
        index = faiss.IndexHNSWFlat(self.dim, self.m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = self.ef_construction
        index.hnsw.efSearch = self.ef_search
        return index

    def __len__(self) -> int:
        return len(self.rows)

    def rebuild(self, vecs: NDArray[np.float32], rows: NDArray[np.int64]) -> None:
        index = self._empty()
        if len(rows):
            index.add(np.ascontiguousarray(vecs[rows], dtype=np.float32))
        with self.lock:
            self.index, self.rows = index, rows.astype(np.int64)

    def add(self, vecs: NDArray[np.float32], rows: NDArray[np.int64]) -> None:
        if len(rows) == 0:
            return
        with self.lock:
            self.index.add(np.ascontiguousarray(vecs[rows], dtype=np.float32))
            self.rows = np.concatenate([self.rows, rows.astype(np.int64)])

    def search(
        self, query: NDArray[np.float32], k: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        """(catalog rows, scores) of the top ``k``, best first."""
        with self.lock:
            n = len(self.rows)
            if n == 0 or k <= 0:
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
            scores, idx = self.index.search(query.reshape(1, -1).astype(np.float32), min(k, n))
            keep = idx[0] >= 0
            return self.rows[idx[0][keep]], scores[0][keep]
