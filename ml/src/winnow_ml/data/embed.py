"""`winnow data embed`: frozen text-encoder embeddings for every article.

Output: ``data/processed/<dataset>/text_emb.<encoder>.npy``, float16, shape
``(n_news + 1, dim)``. Row ``i`` is the article with ``news_idx == i``; row 0 is the padding
row (zeros). L2-normalized before the float16 cast. A manifest next to it records the model,
pinned revision, dimension, row count and checksum.

Resumable: encodes shards of SHARD_SIZE articles into ``emb_<encoder>_shards/`` and skips
shards that already exist, so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray

from winnow_core.text import article_text
from winnow_ml.paths import repo_root
from winnow_ml.util import write_json

BATCH_SIZE = 256
SHARD_SIZE = 8192


@dataclass(frozen=True)
class EncoderSpec:
    key: str
    name: str
    revision: str
    dim: int


def encoder_config() -> dict[str, object]:
    return yaml.safe_load(
        (repo_root() / "config" / "text_encoder.yaml").read_text(encoding="utf-8")
    )


def get_encoder(key: str | None = None) -> EncoderSpec:
    cfg = encoder_config()
    k = key or str(cfg["default"])
    c = cfg["candidates"][k]  # type: ignore[index]
    return EncoderSpec(k, c["name"], c["revision"], int(c["dim"]))


def emb_path(processed: Path, key: str) -> Path:
    return processed / f"text_emb.{key}.npy"


def load_model(enc: EncoderSpec):  # -> SentenceTransformer (lazy import: torch is heavy)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(enc.name, revision=enc.revision, device="cpu")


def encode_texts(model: object, texts: list[str]) -> NDArray[np.float32]:
    out = model.encode(  # type: ignore[attr-defined]
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(out, dtype=np.float32)


def embed_dataset(processed: Path, enc: EncoderSpec) -> Path:
    news = pl.read_parquet(processed / "news.parquet").sort("news_idx")
    texts = [article_text(t, a) for t, a in zip(news["title"], news["abstract"], strict=True)]
    shard_dir = processed / f"emb_{enc.key}_shards"
    shard_dir.mkdir(exist_ok=True)
    model = None
    t0 = time.perf_counter()
    n_shards = (len(texts) + SHARD_SIZE - 1) // SHARD_SIZE
    for s in range(n_shards):
        shard = shard_dir / f"shard-{s:05d}.npy"
        if shard.exists():
            continue
        model = model or load_model(enc)
        vecs = encode_texts(model, texts[s * SHARD_SIZE : (s + 1) * SHARD_SIZE])
        np.save(shard.with_suffix(".tmp.npy"), vecs)
        shard.with_suffix(".tmp.npy").replace(shard)
        done = min((s + 1) * SHARD_SIZE, len(texts))
        rate = done / max(1e-9, time.perf_counter() - t0)
        print(f"  [{enc.key}] {done:,}/{len(texts):,} articles ({rate:.0f}/s)", flush=True)

    mat = np.zeros((len(texts) + 1, enc.dim), dtype=np.float16)
    mat[1:] = np.concatenate([np.load(shard_dir / f"shard-{s:05d}.npy") for s in range(n_shards)])
    out = emb_path(processed, enc.key)
    np.save(out, mat)
    shutil.rmtree(shard_dir)
    write_json(
        out.with_suffix(".json"),
        {
            "encoder": enc.key,
            "model": enc.name,
            "revision": enc.revision,
            "dim": enc.dim,
            "rows": int(mat.shape[0]),
            "row0": "padding (zeros); row i = news_idx i",
            "dtype": "float16, L2-normalized before cast",
            "text": "winnow_core.text.article_text(title, abstract)",
            "texts_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(),
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "seconds": round(time.perf_counter() - t0, 1),
        },
    )
    return out


def load_embeddings(processed: Path, key: str | None = None) -> NDArray[np.float16]:
    return np.load(emb_path(processed, get_encoder(key).key), mmap_mode="r")
