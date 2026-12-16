"""Postgres access for articles and their vectors (plain SQL on the API's schema).

``article_vectors`` stores, per article, the text embedding (384 x float16) and the two item
vectors of one model version (dim x float32 each). Vectors of another version are recomputed
from the stored text embedding when a bundle loads.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import psycopg
from numpy.typing import NDArray

from winnow_recsvc.bundle import Bundle
from winnow_recsvc.catalog import TEXT_DIM, ArticleRows


@dataclass
class NewArticle:
    url: str
    title: str
    summary: str
    first_ingested_at: datetime
    expires_at: datetime
    text_emb: NDArray[np.float16]  # (384,)
    published_at: datetime | None = None
    feed_id: int | None = None
    url_hash: str = ""
    dup_of: int | None = None


def _vec(b: bytes, dtype: type[np.generic], n: int) -> NDArray[np.generic]:
    v = np.frombuffer(b, dtype=dtype)
    if len(v) != n:
        raise ValueError(f"stored vector has {len(v)} values, expected {n}")
    return v


def insert_articles(conn: psycopg.Connection, bundle: Bundle, items: list[NewArticle]) -> list[int]:
    """Classify, embed with the bundle's item towers and insert articles and vectors. Rows
    whose URL already exists are skipped. Returns the new article ids (in input order)."""
    if not items:
        return []
    emb = np.stack([np.asarray(a.text_emb, dtype=np.float16) for a in items])
    cat, sub, conf = bundle.classify(emb)
    tt, rk = bundle.item_vectors(emb, cat, sub)
    ids: list[int] = []
    with conn.cursor() as cur:
        for i, a in enumerate(items):
            cur.execute(
                """INSERT INTO articles (feed_id, url, url_hash, title, summary, published_at,
                       first_ingested_at, category, subcategory, category_conf, dup_of,
                       expires_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (url) DO NOTHING RETURNING id""",
                (
                    a.feed_id,
                    a.url,
                    a.url_hash,
                    a.title,
                    a.summary,
                    a.published_at,
                    a.first_ingested_at,
                    bundle.categories[int(cat[i])],
                    bundle.subcategories[int(sub[i])],
                    float(conf[i]),
                    a.dup_of,
                    a.expires_at,
                ),
            )
            row = cur.fetchone()
            if row is None:
                continue
            aid = int(row[0])
            cur.execute(
                """INSERT INTO article_vectors (article_id, model_version, item_vec, ranker_vec,
                       text_emb) VALUES (%s, %s, %s, %s, %s)""",
                (aid, bundle.version, tt[i].tobytes(), rk[i].tobytes(), emb[i].tobytes()),
            )
            ids.append(aid)
    conn.commit()
    return ids


_SELECT = """
SELECT a.id, a.title, a.summary, a.url, a.category, a.subcategory, a.first_ingested_at,
       a.expires_at, a.dup_of, v.model_version, v.item_vec, v.ranker_vec, v.text_emb
FROM articles a JOIN article_vectors v ON v.article_id = a.id
"""


def load_articles(
    conn: psycopg.Connection,
    bundle: Bundle,
    since: datetime | None = None,
    ids: list[int] | None = None,
) -> ArticleRows:
    """Articles first ingested after ``since`` (or the given ids) with the bundle's vectors.
    Vectors stored for another model version are recomputed and written back."""
    with conn.cursor() as cur:
        if ids is not None:
            cur.execute(_SELECT + " WHERE a.id = ANY(%s) ORDER BY a.id", (ids,))
        else:
            cur.execute(
                _SELECT + " WHERE a.first_ingested_at >= %s ORDER BY a.id",
                (since or datetime(1970, 1, 1, tzinfo=UTC),),
            )
        rows = cur.fetchall()
    n, dim = len(rows), bundle.dim
    cat_code = {c: i for i, c in enumerate(bundle.categories)}
    sub_code = {c: i for i, c in enumerate(bundle.subcategories)}
    emb = np.zeros((n, TEXT_DIM), dtype=np.float16)
    tt = np.zeros((n, dim), dtype=np.float32)
    rk = np.zeros((n, dim), dtype=np.float32)
    stale: list[int] = []
    for i, r in enumerate(rows):
        emb[i] = _vec(r[12], np.float16, TEXT_DIM)
        if r[9] == bundle.version:
            tt[i] = _vec(r[10], np.float32, dim)
            rk[i] = _vec(r[11], np.float32, dim)
        else:
            stale.append(i)
    cat = np.array([cat_code.get(r[4], -1) for r in rows], dtype=np.int64)
    sub = np.array([sub_code.get(r[5], -1) for r in rows], dtype=np.int64)
    if stale:
        s = np.array(stale)
        tt[s], rk[s] = bundle.item_vectors(emb[s], cat[s], sub[s])
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE article_vectors SET model_version = %s, item_vec = %s, ranker_vec = %s "
                "WHERE article_id = %s",
                [(bundle.version, tt[i].tobytes(), rk[i].tobytes(), rows[i][0]) for i in stale],
            )
        conn.commit()
    return ArticleRows(
        ids=np.array([r[0] for r in rows], dtype=np.int64),
        titles=[r[1] for r in rows],
        summaries=[r[2] for r in rows],
        urls=[r[3] for r in rows],
        cat=cat,
        sub=sub,
        first_seen=np.array([r[6].timestamp() for r in rows], dtype=np.float64),
        expires=np.array([r[7].timestamp() for r in rows], dtype=np.float64),
        dup_of=np.array([-1 if r[8] is None else r[8] for r in rows], dtype=np.int64),
        text_emb=emb,
        tt_vec=tt,
        rk_vec=rk,
    )
