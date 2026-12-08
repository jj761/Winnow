"""Embedding + content-cosine tests with a fake encoder (no network, no model download)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from winnow_ml.data import embed as emb_mod
from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.embed import EncoderSpec, emb_path, embed_dataset, get_encoder
from winnow_ml.data.prepare import prepare
from winnow_ml.data.synth import CATEGORIES
from winnow_ml.models.baselines import content_cosine

FAKE = EncoderSpec("fake", "fake/encoder", "0" * 40, len(CATEGORIES) + 8)
CAT_WORDS = {cat: set(vocab) for cat, (_, vocab) in CATEGORIES.items()}


def _fake_encode(_model: object, texts: list[str]) -> np.ndarray:
    """Bag-of-category-words embedding: topic signal like a real encoder, deterministic."""
    out = np.zeros((len(texts), FAKE.dim), dtype=np.float32)
    for i, t in enumerate(texts):
        words = set(t.lower().replace(".", " ").split())
        for j, vocab in enumerate(CAT_WORDS.values()):
            out[i, j] = len(words & vocab)
        out[i, -8:] = np.frombuffer(t.encode()[:32].ljust(32, b"\0"), dtype=np.uint8)[:8] / 255.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("emb") / "mini"
    prepare(get_dataset("mini"), out)
    mp = pytest.MonkeyPatch()
    mp.setattr(emb_mod, "load_model", lambda enc: object())
    mp.setattr(emb_mod, "encode_texts", _fake_encode)
    mp.setattr(emb_mod, "SHARD_SIZE", 300)
    try:
        embed_dataset(out, FAKE)
    finally:
        mp.undo()
    return out


def test_config_pins_revisions() -> None:
    for key in ("minilm", "bge-small"):
        enc = get_encoder(key)
        assert len(enc.revision) == 40 and enc.dim == 384


def test_embedding_layout(processed: Path) -> None:
    mat = np.load(emb_path(processed, "fake"))
    n_news = pl.read_parquet(processed / "news.parquet").height
    assert mat.shape == (n_news + 1, FAKE.dim) and mat.dtype == np.float16
    assert not mat[0].any(), "row 0 is padding"
    norms = np.linalg.norm(mat[1:].astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)
    manifest = json.loads(emb_path(processed, "fake").with_suffix(".json").read_text())
    assert manifest["revision"] == FAKE.revision and manifest["rows"] == n_news + 1
    assert not (processed / "emb_fake_shards").exists()


def test_resume_skips_finished_shards(processed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def counting(model: object, texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        return _fake_encode(model, texts)

    shard_dir = processed / "emb_fake_shards"
    shard_dir.mkdir()
    np.save(shard_dir / "shard-00000.npy", _fake_encode(None, ["x"] * 300))  # pretend shard 0 done
    monkeypatch.setattr(emb_mod, "load_model", lambda enc: object())
    monkeypatch.setattr(emb_mod, "encode_texts", counting)
    monkeypatch.setattr(emb_mod, "SHARD_SIZE", 300)
    embed_dataset(processed, FAKE)
    n_news = pl.read_parquet(processed / "news.parquet").height
    assert sum(calls) == n_news - 300, "shard 0 must not be re-encoded"
    embed_dataset(processed, FAKE)  # restore a clean matrix for other tests


def test_content_cosine_beats_random(processed: Path) -> None:
    mat = np.load(emb_path(processed, "fake"))
    metrics = content_cosine.evaluate(processed, "val", mat)
    assert metrics["auc"] > 0.6
    assert metrics["n_impressions"] == 355


def test_content_cosine_seen_new_slices(processed: Path) -> None:
    mat = np.load(emb_path(processed, "fake"))
    m = content_cosine.evaluate(processed, "val", mat, slices=True)
    for name in ("seen", "new"):
        assert 0 < m[f"{name}/n_impressions"] <= m["n_impressions"]
        assert m[f"{name}/n_auc_undefined"] == 0, "degenerate impressions must be dropped"
    mask = content_cosine.seen_mask(processed)
    assert not mask[0], "padding row is never seen"
    assert mask.sum() < len(mask) - 1, "the fixture has articles unseen in train"


def test_slice_drops_degenerate_lists() -> None:
    labels = [np.array([1, 0, 0], dtype=np.int8), np.array([1, 0], dtype=np.int8)]
    scores = [np.array([0.9, 0.1, 0.5]), np.array([0.2, 0.3])]
    cands = [np.array([1, 2, 3]), np.array([1, 2])]
    keep = np.array([False, True, False, True])  # keeps news 1 and 3
    sl, ss = content_cosine._slice(labels, scores, cands, keep)  # pyright: ignore[reportPrivateUsage]
    assert len(sl) == 1, "impression 2 keeps only a click, so it is dropped"
    assert sl[0].tolist() == [1, 0] and ss[0].tolist() == [0.9, 0.5]
