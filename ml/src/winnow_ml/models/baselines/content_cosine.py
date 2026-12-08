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


def seen_mask(processed: Path) -> NDArray[np.bool_]:
    """Boolean mask over ``news_idx``: True if the article appears in a train impression or in
    a train-file history (the same "seen" definition `winnow data validate` uses)."""
    n_rows = pl.scan_parquet(processed / "news.parquet").select(pl.col("news_idx").max()).collect().item() + 1
    cands = (
        pl.scan_parquet(processed / "impressions.parquet")
        .filter(pl.col("split") == "train")
        .select(pl.col("cand_idx").explode())
    )
    hist = (
        pl.scan_parquet(processed / "history.parquet")
        .filter(pl.col("src") == "train")
        .select(pl.col("hist_idx").explode().alias("cand_idx"))
    )
    ids = pl.concat([cands, hist]).drop_nulls().unique().collect()["cand_idx"].to_numpy()
    mask = np.zeros(n_rows, dtype=np.bool_)
    mask[ids] = True
    return mask


def _slice(
    labels: list[NDArray[np.int8]],
    scores: list[NDArray[np.float64]],
    cands: list[NDArray[np.int64]],
    keep: NDArray[np.bool_],
) -> tuple[list[NDArray[np.int8]], list[NDArray[np.float64]]]:
    """Restrict each impression to the candidates where ``keep[cand]`` holds. Impressions whose
    restricted list lacks a click or a non-click are dropped: every metric is then defined, and
    all-positive lists cannot inflate nDCG."""
    out_l: list[NDArray[np.int8]] = []
    out_s: list[NDArray[np.float64]] = []
    for y, s, c in zip(labels, scores, cands, strict=True):
        m = keep[c]
        ym = y[m]
        if 0 < int(ym.sum()) < len(ym):
            out_l.append(ym)
            out_s.append(s[m])
    return out_l, out_s


def evaluate(
    processed: Path, split: str, emb: NDArray[np.floating], slices: bool = False
) -> dict[str, float]:
    """Mean metrics over the split. With ``slices``, also ``seen/<metric>`` and ``new/<metric>``:
    the same scores restricted to candidates seen / unseen in train."""
    labels, scores = score_split(processed, split, emb)
    out = mean_metrics(per_impression(labels, scores))
    if slices:
        imps = pl.read_parquet(processed / "impressions.parquet", columns=["split", "cand_idx"])
        cands = [np.asarray(c) for c in imps.filter(pl.col("split") == split)["cand_idx"].to_list()]
        seen = seen_mask(processed)
        for name, keep in (("seen", seen), ("new", ~seen)):
            sl, ss = _slice(labels, scores, cands, keep)
            for k, v in mean_metrics(per_impression(sl, ss)).items():
                out[f"{name}/{k}"] = v
    return out
