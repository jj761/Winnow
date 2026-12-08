"""Ranking evaluation of candidate scores: overall, seen / new candidates, and by category.

Slices. A slice keeps, within every impression, only the candidates of one kind (seen in
train, new, or one category) and drops impressions left without at least one click and one
non-click. Every metric is then defined, and all-click lists cannot inflate nDCG. Slice lists
are shorter than full lists, so compare models within a slice, never slices with each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from winnow_ml.eval.data import NewsMeta, SplitData
from winnow_ml.eval.metrics import FloatArray, flat_metrics, mean_metrics


def restrict(
    labels: NDArray[np.integer],
    scores: NDArray[np.floating],
    offsets: NDArray[np.int64],
    keep: NDArray[np.bool_],
) -> tuple[NDArray[np.integer], NDArray[np.floating], NDArray[np.int64]]:
    """Keep candidates where ``keep`` holds (flat mask), then drop impressions without both a
    click and a non-click. Returns the reduced flat arrays and offsets."""
    n_imp = len(offsets) - 1
    imp = np.repeat(np.arange(n_imp), np.diff(offsets))
    y = np.asarray(labels)
    kept = np.bincount(imp, weights=keep, minlength=n_imp)
    clicks = np.bincount(imp, weights=keep * (y > 0), minlength=n_imp)
    good_imp = (clicks > 0) & (clicks < kept)
    mask = keep & good_imp[imp]
    sizes = np.bincount(imp[mask], minlength=n_imp)[good_imp]
    new_offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
    new_offsets[1:] = np.cumsum(sizes)
    return y[mask], np.asarray(scores)[mask], new_offsets


def slice_means(
    labels: NDArray[np.integer],
    scores: NDArray[np.floating],
    offsets: NDArray[np.int64],
    keep: NDArray[np.bool_],
) -> dict[str, float]:
    y, s, o = restrict(labels, scores, offsets, keep)
    if len(o) == 1:
        return {"n_impressions": 0.0}
    return mean_metrics(flat_metrics(y, s, o))


@dataclass
class RankingResult:
    overall: dict[str, float]
    slices: dict[str, dict[str, float]]  # "seen", "new"
    by_category: dict[str, dict[str, float]]
    per_impression: dict[str, FloatArray]  # overall metrics, one value per impression

    def flat(self) -> dict[str, float]:
        out = dict(self.overall)
        for name, m in self.slices.items():
            out.update({f"{name}/{k}": v for k, v in m.items()})
        return out


def evaluate_ranking(
    split: SplitData,
    scores: NDArray[np.floating],
    seen: NDArray[np.bool_] | None = None,
    meta: NewsMeta | None = None,
) -> RankingResult:
    if len(scores) != len(split.cand):
        raise ValueError("one score per candidate expected")
    per_imp = flat_metrics(split.label, scores, split.offsets)
    slices: dict[str, dict[str, float]] = {}
    if seen is not None:
        is_seen = seen[split.cand]
        slices["seen"] = slice_means(split.label, scores, split.offsets, is_seen)
        slices["new"] = slice_means(split.label, scores, split.offsets, ~is_seen)
    by_cat: dict[str, dict[str, float]] = {}
    if meta is not None:
        cand_cat = meta.category[split.cand]
        for code, name in enumerate(meta.category_names):
            m = slice_means(split.label, scores, split.offsets, cand_cat == code)
            if m["n_impressions"] > 0:
                by_cat[name] = m
    return RankingResult(mean_metrics(per_imp), slices, by_cat, per_imp)
