"""HNSW index over unit item vectors (PLAN §8.4).

Inner product on L2-normalized vectors is cosine similarity. ``IndexHNSWFlat`` with M=32 and
efConstruction=200; ``efSearch`` is tuned by `winnow_ml.ann.bench`. FAISS searches with
``max(efSearch, k)`` candidates, so for k=500 any efSearch below 500 behaves like 500.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import faiss  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
from numpy.typing import NDArray

M = 32
EF_CONSTRUCTION = 200


@dataclass
class BuiltIndex:
    index: faiss.Index
    build_seconds: float
    bytes: int


def index_bytes(index: faiss.Index) -> int:
    return int(faiss.serialize_index(index).size)


def build_hnsw(
    vectors: NDArray[np.float32], m: int = M, ef_construction: int = EF_CONSTRUCTION
) -> BuiltIndex:
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexHNSWFlat(x.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    t0 = time.perf_counter()
    index.add(x)
    return BuiltIndex(index, time.perf_counter() - t0, index_bytes(index))


def build_exact(vectors: NDArray[np.float32]) -> BuiltIndex:
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(x.shape[1])
    t0 = time.perf_counter()
    index.add(x)
    return BuiltIndex(index, time.perf_counter() - t0, index_bytes(index))


def set_ef_search(index: faiss.Index, ef: int) -> None:
    hnsw: Any = faiss.downcast_index(index)
    hnsw.hnsw.efSearch = ef


def search(index: faiss.Index, queries: NDArray[np.float32], k: int) -> NDArray[np.int64]:
    _, ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
    return ids


def recall_at_k(approx: NDArray[np.int64], exact: NDArray[np.int64]) -> float:
    """Mean share of each query's exact top-k found in its approximate top-k."""
    k = exact.shape[1]
    hits = [
        len(np.intersect1d(a, e, assume_unique=True)) for a, e in zip(approx, exact, strict=True)
    ]
    return float(np.mean(hits) / k)


def search_scored(
    index: faiss.Index, queries: NDArray[np.float32], k: int
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    scores, ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
    return scores, ids


def epsilon_recall(
    approx_scores: NDArray[np.float32], exact_kth: NDArray[np.float32], eps: float
) -> float:
    """Share of returned items whose score is within ``eps`` of the exact k-th score (as in
    ann-benchmarks' epsilon recall). Plain recall counts a swap between near-tied items as a
    miss; this does not."""
    return float(np.mean(approx_scores >= exact_kth[:, None] - eps))


def query_latencies_ms(
    index: faiss.Index, queries: NDArray[np.float32], k: int
) -> NDArray[np.float64]:
    """One query at a time on one thread, as a serving request would run."""
    q = np.ascontiguousarray(queries, dtype=np.float32)
    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        out = np.empty(len(q), dtype=np.float64)
        for i in range(len(q)):
            t0 = time.perf_counter()
            index.search(q[i : i + 1], k)
            out[i] = (time.perf_counter() - t0) * 1000
    finally:
        faiss.omp_set_num_threads(before)
    return out
