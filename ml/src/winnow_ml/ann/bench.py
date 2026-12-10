"""ANN benchmark (`winnow ann bench`, PLAN §8.4).

Queries are two-tower user vectors of a seeded sample of val users. Three pools:

* ``day``: one MIND day pool (val), about the size of the live pool;
* ``all``: every MIND article;
* ``synthetic_1m``: 1M vectors made from MIND item vectors plus small Gaussian noise,
  re-normalized, to show how HNSW scales.

For each pool: exact top-k by ``IndexFlatIP`` (the ground truth), an HNSW build (time,
serialized size), and an ``efSearch`` sweep with Recall@k relative to exact search and
single-thread, one-query-at-a-time latency (p50 / p99). The chosen ``efSearch`` is the smallest
value with Recall@500 >= 0.95 on the ``all`` pool (the stricter of the real pools).

Plain recall also counts swaps between near-tied items as misses. When a model's top 500 spans a
narrow score range (reported as ``exact.score_span``) that understates quality, so the sweep also
reports epsilon recall at ``EPS`` (cosine units).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from winnow_ml.ann.hnsw import (
    build_exact,
    build_hnsw,
    epsilon_recall,
    query_latencies_ms,
    recall_at_k,
    search_scored,
    set_ef_search,
)

K = 500
TARGET_RECALL = 0.95
EF_GRID = (500, 600, 800, 1000, 1500, 2000, 3000)
N_QUERIES = 2000
N_LATENCY = 500
SYNTH_SIZE = 1_000_000
SYNTH_SIGMA = 0.02  # per dimension; noise norm ~0.23 against unit vectors
EPS = 0.01


def synthetic_pool(
    item_vecs: NDArray[np.float32], size: int, sigma: float, seed: int = 0
) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    base = item_vecs[rng.integers(0, len(item_vecs), size)]
    x = base + rng.normal(0, sigma, base.shape).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def bench_pool(
    vectors: NDArray[np.float32],
    queries: NDArray[np.float32],
    ef_grid: tuple[int, ...] = EF_GRID,
    k: int = K,
    n_latency: int = N_LATENCY,
    log: bool = True,
) -> dict[str, Any]:
    k = min(k, len(vectors))
    exact = build_exact(vectors)
    exact_scores, truth = search_scored(exact.index, queries, k)
    kth = exact_scores[:, -1]
    lat_exact = query_latencies_ms(exact.index, queries[:n_latency], k)
    hnsw = build_hnsw(vectors)
    rows: list[dict[str, float]] = []
    for ef in ef_grid:
        set_ef_search(hnsw.index, ef)
        scores, ids = search_scored(hnsw.index, queries, k)
        rec = recall_at_k(ids, truth)
        eps_rec = epsilon_recall(scores, kth, EPS)
        lat = query_latencies_ms(hnsw.index, queries[:n_latency], k)
        rows.append(
            {
                "ef_search": ef,
                f"recall@{k}": rec,
                f"eps_recall@{k}": eps_rec,
                "p50_ms": float(np.percentile(lat, 50)),
                "p99_ms": float(np.percentile(lat, 99)),
            }
        )
        if log:
            print(
                f"    ef {ef}: recall@{k} {rec:.4f} (eps {eps_rec:.4f}), p50 {rows[-1]['p50_ms']:.2f} ms, "
                f"p99 {rows[-1]['p99_ms']:.2f} ms",
                flush=True,
            )
    ok = [r["ef_search"] for r in rows if r[f"recall@{k}"] >= TARGET_RECALL]
    return {
        "size": len(vectors),
        "k": k,
        "hnsw": {
            "build_seconds": round(hnsw.build_seconds, 2),
            "megabytes": round(hnsw.bytes / 2**20, 1),
            "sweep": rows,
            "min_ef_for_target": int(min(ok)) if ok else None,
        },
        "exact": {
            "megabytes": round(exact.bytes / 2**20, 1),
            "score_span": float(np.mean(exact_scores[:, 0] - kth)),
            "p50_ms": float(np.percentile(lat_exact, 50)),
            "p99_ms": float(np.percentile(lat_exact, 99)),
        },
    }


def run_bench(
    item_vecs: NDArray[np.float32],
    queries: NDArray[np.float32],
    day_pool: NDArray[np.int64],
    synth_size: int = SYNTH_SIZE,
    log: bool = True,
    **kw: Any,
) -> dict[str, Any]:
    """``item_vecs`` has one row per ``news_idx`` (row 0 padding); ``day_pool`` holds news_idx."""
    say = print if log else (lambda *_a, **_k: None)
    real = item_vecs[1:]
    pools = {
        "day": item_vecs[day_pool],
        "all": real,
        "synthetic_1m": synthetic_pool(real, synth_size, SYNTH_SIGMA),
    }
    out: dict[str, Any] = {
        "queries": len(queries),
        "target_recall": TARGET_RECALL,
        "eps": EPS,
        "pools": {},
    }
    for name, vecs in pools.items():
        say(f"  [ann] pool {name}: {len(vecs):,} vectors", flush=True)
        out["pools"][name] = bench_pool(vecs, queries, log=log, **kw)
    chosen = out["pools"]["all"]["hnsw"]["min_ef_for_target"]
    out["chosen_ef_search"] = chosen
    return out


def plot_bench(result: dict[str, Any], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in result["pools"].items():
        k = r["k"]
        sweep = r["hnsw"]["sweep"]
        ax.plot(
            [s["p50_ms"] for s in sweep],
            [s[f"recall@{k}"] for s in sweep],
            marker="o",
            label=f"HNSW, {name} ({r['size']:,})",
        )
        ax.scatter([r["exact"]["p50_ms"]], [1.0], marker="x", s=60, label=f"exact, {name}")
    ax.axhline(result["target_recall"], color="grey", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("p50 latency per query, one thread (ms, log scale)")
    ax.set_ylabel("Recall@500 vs exact search")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
