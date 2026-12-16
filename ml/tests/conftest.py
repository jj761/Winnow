"""Shared pytest setup for the ml tests.

Hypothesis's ``too_slow`` health check times input generation. After the BPR-MF tests have
imported torch and trained, the process holds a heap of ~400k objects, and the garbage
collector's passes over it make generating even tiny inputs look slow. That is a property of
the test process, not of the strategies, so only that one check is suppressed: every example
still runs and every assertion still applies.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, settings

from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.prepare import prepare

settings.register_profile("winnow", suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("winnow")


@pytest.fixture(scope="session")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic mini-MIND fixture, prepared once per test session."""
    out = tmp_path_factory.mktemp("eval") / "mini"
    prepare(get_dataset("mini"), out)
    return out


@pytest.fixture(scope="session")
def topic_emb(processed: Path) -> np.ndarray:
    """Category one-hot plus noise, unit length: a topical embedding without a real encoder."""
    news = pl.read_parquet(processed / "news.parquet", columns=["news_idx", "category"])
    cats = sorted(news["category"].unique().to_list())
    rng = np.random.default_rng(0)
    emb = np.zeros((int(news["news_idx"].max()) + 1, len(cats) + 4), dtype=np.float32)  # type: ignore[arg-type]
    for idx, cat in news.iter_rows():
        emb[idx, cats.index(cat)] = 1.0
        emb[idx, len(cats) :] = rng.normal(0, 0.3, 4)
    emb[1:] /= np.linalg.norm(emb[1:], axis=1, keepdims=True)
    return emb.astype(np.float16)
