"""MIND ranking metrics, computed per impression and then averaged.

These follow the official MIND evaluation script (also used by Microsoft's
`recommenders` library):

* **AUC**: ROC-AUC of the scores against click labels within one impression (identical to
  ``sklearn.metrics.roc_auc_score``; ties get average ranks).
* **MRR**: sort by score (descending); ``sum(label / rank) / sum(label)``.
* **nDCG@k**: gains ``2**label - 1``, discounts ``log2(rank + 1)``, divided by the ideal
  DCG.

Ties. The official script sorts with ``np.argsort(score)[::-1]``, whose order among tied
scores depends on numpy's sort algorithm. We use a *stable* descending sort, so tied
candidates keep their input order. That is deterministic and equal to the official result
whenever scores are distinct, which holds for any learned model (tested). Random baselines
use continuous scores, so ties have probability ~0.

An impression must contain at least one click and one non-click for AUC to be defined.
MIND impressions always have a click. Impressions with only clicks get AUC = NaN and are
excluded by ``mean_metrics``, which reports how many were excluded.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

FloatArray = NDArray[np.float64]


def _desc_order(scores: NDArray[np.floating]) -> NDArray[np.intp]:
    # stable descending: negate, then stable ascending sort
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def auc(labels: NDArray[np.integer], scores: NDArray[np.floating]) -> float:
    """Mann-Whitney AUC with average ranks for ties (== sklearn roc_auc_score)."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")  # 1-based, ties averaged
    sum_pos_ranks = float(ranks[y == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def mrr(labels: NDArray[np.integer], scores: NDArray[np.floating]) -> float:
    y = np.asarray(labels, dtype=np.float64)[_desc_order(scores)]
    total = y.sum()
    if total == 0:
        return float("nan")
    return float((y / np.arange(1, len(y) + 1)).sum() / total)


def _dcg(y_sorted: FloatArray, k: int) -> float:
    y = y_sorted[:k]
    gains = 2.0**y - 1.0
    discounts = np.log2(np.arange(len(y)) + 2.0)
    return float((gains / discounts).sum())


def ndcg(labels: NDArray[np.integer], scores: NDArray[np.floating], k: int) -> float:
    y = np.asarray(labels, dtype=np.float64)
    ideal = _dcg(np.sort(y)[::-1], k)
    if ideal == 0:
        return float("nan")
    return _dcg(y[_desc_order(scores)], k) / ideal


METRIC_NAMES = ("auc", "mrr", "ndcg@5", "ndcg@10")


def impression_metrics(
    labels: NDArray[np.integer], scores: NDArray[np.floating]
) -> dict[str, float]:
    return {
        "auc": auc(labels, scores),
        "mrr": mrr(labels, scores),
        "ndcg@5": ndcg(labels, scores, 5),
        "ndcg@10": ndcg(labels, scores, 10),
    }


def per_impression(
    labels: Iterable[Sequence[int] | NDArray[np.integer]],
    scores: Iterable[Sequence[float] | NDArray[np.floating]],
) -> dict[str, FloatArray]:
    """Metric arrays, one value per impression (NaN where undefined)."""
    rows = [
        impression_metrics(np.asarray(y), np.asarray(s, dtype=np.float64))
        for y, s in zip(labels, scores, strict=True)
    ]
    return {m: np.array([r[m] for r in rows], dtype=np.float64) for m in METRIC_NAMES}


def mean_metrics(per_imp: dict[str, FloatArray]) -> dict[str, float]:
    """Average over impressions where the metric is defined; also counts exclusions."""
    out: dict[str, float] = {}
    for name, values in per_imp.items():
        ok = ~np.isnan(values)
        out[name] = float(values[ok].mean()) if ok.any() else float("nan")
    out["n_impressions"] = float(len(next(iter(per_imp.values()))))
    out["n_auc_undefined"] = float(np.isnan(per_imp["auc"]).sum())
    return out
