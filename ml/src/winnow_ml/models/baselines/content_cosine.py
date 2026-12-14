"""`content-cosine` baseline: no training.

score(user, candidate) = cos(text_emb(candidate), mean(text_emb(history))).

Users with an empty history get score 0 for every candidate, so the metrics' stable
tie-break falls back to MIND's shuffled candidate order, which is effectively random.
Used at M1 to choose the text encoder, and from M2 on as a reported baseline (setting S:
it reads only the History field).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from winnow_ml.eval.data import (
    Histories,
    SplitData,
    history_src,
    load_histories,
    load_split,
    seen_mask,
)
from winnow_ml.eval.ranking import evaluate_ranking
from winnow_ml.models.baselines.base import BaselineRun, EvalContext

USER_CHUNK = 20_000
CAND_CHUNK = 1_000_000


class UserVectors:
    """L2-normalized mean history embedding per user (zero vector if no history)."""

    def __init__(
        self, hist: Histories, emb: NDArray[np.floating], users: NDArray[np.int32]
    ) -> None:
        users = np.unique(users)
        self.row = np.full(len(hist.row), -1, dtype=np.int64)
        self.row[users] = np.arange(len(users))
        self.mat = np.zeros((len(users), emb.shape[1]), dtype=np.float32)
        for start in range(0, len(users), USER_CHUNK):
            chunk = users[start : start + USER_CHUNK]
            r = hist.row[chunk]
            has = r >= 0
            lo, hi = hist.offsets[r[has]], hist.offsets[r[has] + 1]
            nonempty = hi > lo
            lo, hi = lo[nonempty], hi[nonempty]
            if len(lo) == 0:
                continue
            idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)])
            vecs = np.asarray(emb[hist.items[idx]], dtype=np.float32)
            starts = np.r_[0, np.cumsum(hi - lo)[:-1]]
            sums = np.add.reduceat(vecs, starts, axis=0)
            norms = np.linalg.norm(sums, axis=1, keepdims=True)
            target = start + np.flatnonzero(has)[nonempty]
            ok = norms[:, 0] > 0
            self.mat[target[ok]] = sums[ok] / norms[ok]

    def of(self, users: NDArray[np.int32]) -> NDArray[np.float32]:
        return self.mat[self.row[users]]


class CosineItemScorer:
    personalized = True

    def __init__(self, uvec: UserVectors, emb: NDArray[np.floating]) -> None:
        self.uvec = uvec
        self.emb = emb
        self._items: NDArray[np.int32] | None = None
        self._item_mat: NDArray[np.float32] = np.empty((0, 0), dtype=np.float32)

    def score(self, users: NDArray[np.int32], items: NDArray[np.int32]) -> NDArray[np.float32]:
        if self._items is None or not np.array_equal(self._items, items):
            self._items = items
            self._item_mat = np.ascontiguousarray(np.asarray(self.emb[items], dtype=np.float32).T)
        return self.uvec.of(users) @ self._item_mat


def score_candidates(
    split: SplitData, hist: Histories, emb: NDArray[np.floating]
) -> NDArray[np.float64]:
    uvec = UserVectors(hist, emb, split.user_idx)
    return _score(split, uvec, emb)


def _score(split: SplitData, uvec: UserVectors, emb: NDArray[np.floating]) -> NDArray[np.float64]:
    out = np.empty(len(split.cand), dtype=np.float64)
    users = split.user_of_cand
    for start in range(0, len(split.cand), CAND_CHUNK):
        sl = slice(start, start + CAND_CHUNK)
        c = np.asarray(emb[split.cand[sl]], dtype=np.float32)
        out[sl] = np.einsum("ij,ij->i", c, uvec.of(users[sl]))
    return out


def run(ctx: EvalContext) -> BaselineRun:
    uvec = UserVectors(ctx.histories, ctx.emb, ctx.split.user_idx)
    return BaselineRun(
        scores=_score(ctx.split, uvec, ctx.emb),
        item_scorer=CosineItemScorer(uvec, ctx.emb),
        info={"encoder": ctx.encoder or "default"},
    )


def evaluate(
    processed: Path, split: str, emb: NDArray[np.floating], slices: bool = False
) -> dict[str, float]:
    """Mean metrics over the split. With ``slices``, also ``seen/<metric>`` and ``new/<metric>``
    (candidates seen / unseen in train; see `winnow_ml.eval.ranking`). Used by the encoder
    bake-off."""
    sd = load_split(processed, split)
    scores = score_candidates(sd, load_histories(processed, history_src(split)), emb)
    seen = seen_mask(processed) if slices else None
    return evaluate_ranking(sd, scores, seen).flat()
