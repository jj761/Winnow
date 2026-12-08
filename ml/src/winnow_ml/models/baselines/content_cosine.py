"""`content-cosine` baseline: no training.

score(user, candidate) = cos(text_emb(candidate), mean(text_emb(history))).

Users with an empty history get score 0 for every candidate, so the metrics' stable
tie-break falls back to MIND's shuffled candidate order, which is effectively random.
Used at M1 to choose the text encoder, and at M2 as a reported baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from winnow_ml.eval.metrics import mean_metrics, per_impression


def user_vectors(
    history: pl.DataFrame, emb: NDArray[np.floating], users: set[int], src: str
) -> dict[int, NDArray[np.float32]]:
    """Mean of history embeddings, L2-normalized, for the given users and raw file."""
    out: dict[int, NDArray[np.float32]] = {}
    rows = history.filter((pl.col("src") == src) & pl.col("user_idx").is_in(list(users)))
    for uid, hist in rows.select("user_idx", "hist_idx").iter_rows():
        if not hist:
            continue
        v = np.asarray(emb[np.asarray(hist)], dtype=np.float32).mean(axis=0)
        n = float(np.linalg.norm(v))
        if n > 0:
            out[int(uid)] = v / n
    return out


def score_split(
    processed: Path, split: str, emb: NDArray[np.floating]
) -> tuple[list[NDArray[np.int8]], list[NDArray[np.float64]]]:
    imps = pl.read_parquet(processed / "impressions.parquet").filter(pl.col("split") == split)
    history = pl.read_parquet(processed / "history.parquet")
    src = "test" if split == "test" else "train"
    uvec = user_vectors(history, emb, set(imps["user_idx"].unique().to_list()), src)
    labels: list[NDArray[np.int8]] = []
    scores: list[NDArray[np.float64]] = []
    for uid, cands, lab in imps.select("user_idx", "cand_idx", "label").iter_rows():
        c = np.asarray(cands)
        u = uvec.get(int(uid))
        s = np.zeros(len(c)) if u is None else np.asarray(emb[c], dtype=np.float32) @ u
        labels.append(np.asarray(lab, dtype=np.int8))
        scores.append(np.asarray(s, dtype=np.float64))
    return labels, scores


def evaluate(processed: Path, split: str, emb: NDArray[np.floating]) -> dict[str, float]:
    labels, scores = score_split(processed, split, emb)
    return mean_metrics(per_impression(labels, scores))
