"""Load articles into the serving database without the live ingest worker.

``winnow serve seed`` takes articles from the synthetic serving fixture or from a prepared MIND
dataset, spreads their ingest times over the last ``hours`` (so they look like a live pool),
classifies and embeds them with a model bundle, and inserts them into Postgres. MIND rows stay
on this machine: the database is local, like the rest of ``data/``.

New article ids are published on ``articles:new``, so a running recsvc picks them up.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl


def _rows(source: str, limit: int, seed: int) -> tuple[pl.DataFrame, np.ndarray]:
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.embed import load_embeddings
    from winnow_ml.paths import repo_root

    rng = np.random.default_rng(seed)
    if source == "fixture":
        d = repo_root() / "tests" / "fixtures" / "serving"
        arts = pl.read_parquet(d / "articles.parquet")
        emb = np.load(d / "text_emb.npy")
        df = pl.DataFrame(
            {
                "key": [f"mini-{i}" for i in arts["news_idx"].to_list()],
                "title": arts["title"],
                "abstract": arts["abstract"],
            }
        )
    else:
        processed = get_dataset(source).processed_dir
        news = pl.read_parquet(processed / "news.parquet").filter(pl.col("news_idx") > 0)
        all_emb = load_embeddings(processed)
        emb = np.asarray(all_emb[news["news_idx"].to_numpy()])
        df = news.select(pl.col("news_id").alias("key"), "title", "abstract")
    take = rng.permutation(len(df))[: min(limit, len(df))]
    take.sort()
    return df[take.tolist()], emb[take]


def seed_articles(
    source: str,
    database_url: str,
    redis_url: str | None,
    bundle_dir: Path,
    limit: int = 3000,
    hours: float = 60.0,
    seed: int = 0,
    now: datetime | None = None,
) -> list[int]:
    import psycopg

    from winnow_recsvc.bundle import Bundle
    from winnow_recsvc.db import NewArticle, insert_articles

    now = now or datetime.now(UTC)
    df, emb = _rows(source, limit, seed)
    rng = np.random.default_rng(seed + 1)
    ages = rng.uniform(0.0, hours, len(df))
    bundle = Bundle.load(bundle_dir, bundle_dir.name, threads=4)
    items = [
        NewArticle(
            url=f"https://example.com/{source}/{key}",
            url_hash=key,
            title=title or "",
            summary=(abstract or "")[:300],
            first_ingested_at=now - timedelta(hours=float(age)),
            expires_at=now - timedelta(hours=float(age)) + timedelta(hours=72),
            text_emb=emb[i].astype(np.float16),
        )
        for i, (key, title, abstract, age) in enumerate(
            zip(df["key"], df["title"], df["abstract"], ages, strict=True)
        )
    ]
    ids: list[int] = []
    with psycopg.connect(database_url) as conn:
        for start in range(0, len(items), 500):
            ids += insert_articles(conn, bundle, items[start : start + 500])
    if redis_url and ids:
        import redis

        client = redis.Redis.from_url(redis_url)
        for start in range(0, len(ids), 1000):
            client.publish("articles:new", ",".join(str(i) for i in ids[start : start + 1000]))
    return ids
