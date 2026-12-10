"""HNSW index helpers and the ANN benchmark on small random data."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from winnow_ml.ann.bench import bench_pool, plot_bench, run_bench, synthetic_pool
from winnow_ml.ann.hnsw import (
    build_exact,
    build_hnsw,
    epsilon_recall,
    recall_at_k,
    search,
    set_ef_search,
)


def _unit(n: int, d: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_recall_at_k() -> None:
    exact = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    approx = np.array([[4, 3, 9, 1], [5, 6, 7, 8]])
    assert recall_at_k(approx, exact) == (3 / 4 + 1) / 2


def test_epsilon_recall_forgives_near_ties() -> None:
    kth = np.array([0.5, 0.8], dtype=np.float32)
    returned = np.array([[0.9, 0.5, 0.495, 0.3], [0.8, 0.85, 0.795, 0.7]], dtype=np.float32)
    assert epsilon_recall(returned, kth, 0.0) == 4 / 8
    assert epsilon_recall(returned, kth, 0.01) == 6 / 8


def test_hnsw_finds_the_exact_neighbours_with_a_wide_search() -> None:
    x, q = _unit(3000, 32), _unit(40, 32, seed=1)
    truth = search(build_exact(x).index, q, 50)
    hnsw = build_hnsw(x)
    set_ef_search(hnsw.index, 400)
    assert recall_at_k(search(hnsw.index, q, 50), truth) > 0.98
    assert hnsw.bytes > x.nbytes  # vectors plus graph links


def test_synthetic_pool_is_unit_length_and_near_its_base() -> None:
    base = _unit(100, 16)
    s = synthetic_pool(base, 1000, 0.02)
    assert s.shape == (1000, 16)
    assert np.allclose(np.linalg.norm(s, axis=1), 1, atol=1e-5)
    assert (s @ base.T).max(axis=1).min() > 0.8


def test_bench_reports_every_pool_and_a_figure(tmp_path: Path) -> None:
    items = np.vstack([np.zeros((1, 32), dtype=np.float32), _unit(2000, 32)])
    q = _unit(30, 32, seed=2)
    r = run_bench(
        items, q, np.arange(1, 600), synth_size=3000, log=False, ef_grid=(500, 1000), n_latency=10
    )
    assert set(r["pools"]) == {"day", "all", "synthetic_1m"}
    day = r["pools"]["day"]
    assert day["size"] == 599 and day["k"] == 500
    assert all(0 <= s["recall@500"] <= s["eps_recall@500"] <= 1 for s in day["hnsw"]["sweep"])
    assert day["exact"]["score_span"] >= 0
    assert r["chosen_ef_search"] in (500, 1000, None)
    plot_bench(r, tmp_path / "ann.png", "test")
    assert (tmp_path / "ann.png").stat().st_size > 0


def test_bench_pool_caps_k_at_the_pool_size() -> None:
    r = bench_pool(_unit(100, 8), _unit(5, 8, seed=3), ef_grid=(500,), n_latency=5, log=False)
    assert r["k"] == 100
    assert r["hnsw"]["sweep"][0]["recall@100"] == 1.0
