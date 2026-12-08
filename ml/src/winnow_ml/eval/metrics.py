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

Two implementations: the scalar functions below (one impression at a time, the readable
reference) and ``flat_metrics`` (all impressions at once over a flat layout, used for real
evaluation). Tests check that both give the same numbers, ties included.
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


def desc_rank(scores: NDArray[np.floating], offsets: NDArray[np.int64]) -> NDArray[np.int64]:
    """1-based rank of every candidate within its impression: score descending, ties in input
    order (the same stable rule as the scalar functions). Impression ``j`` owns the flat
    slice ``offsets[j]:offsets[j + 1]``."""
    s = np.asarray(scores, dtype=np.float64)
    sizes = np.diff(offsets)
    imp = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.arange(len(s)) - np.repeat(offsets[:-1], sizes)
    order = np.lexsort((pos, -s, imp))
    rank = np.empty(len(s), dtype=np.int64)
    rank[order] = np.arange(len(s)) - offsets[:-1][imp[order]] + 1
    return rank


def _ideal_dcg_table(k: int) -> FloatArray:
    """``table[m]`` = ideal DCG@k with ``m`` clicks (binary gains)."""
    disc = np.concatenate([[0.0], 1.0 / np.log2(np.arange(1, k + 1) + 1.0)])
    return np.cumsum(disc)


def flat_metrics(
    labels: NDArray[np.number], scores: NDArray[np.floating], offsets: NDArray[np.int64]
) -> dict[str, FloatArray]:
    """Per-impression AUC, MRR and nDCG@5/10 for many impressions at once.

    ``labels`` and ``scores`` are flat over all candidates; impression ``j`` owns
    ``offsets[j]:offsets[j + 1]``. Labels must be binary (MIND clicks). Returns one value per
    impression (NaN where undefined), identical to the scalar functions."""
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.int64)
    if y.size and not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("flat_metrics expects binary labels")
    n_imp = len(offsets) - 1
    sizes = np.diff(offsets)
    imp = np.repeat(np.arange(n_imp), sizes)
    n_pos = np.bincount(imp, weights=y, minlength=n_imp)
    n_neg = sizes - n_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        # MRR and nDCG: stable descending rank
        rank = desc_rank(s, offsets)
        mrr_v = np.bincount(imp, weights=y / rank, minlength=n_imp) / n_pos
        out: dict[str, FloatArray] = {"auc": np.empty(0), "mrr": np.where(n_pos > 0, mrr_v, np.nan)}
        for k in (5, 10):
            gain = y * (rank <= k) / np.log2(rank + 1.0)
            dcg = np.bincount(imp, weights=gain, minlength=n_imp)
            ideal = _ideal_dcg_table(k)[np.minimum(n_pos, k).astype(np.int64)]
            out[f"ndcg@{k}"] = np.where(n_pos > 0, dcg / ideal, np.nan)

        # AUC: ascending average ranks within each impression (ties averaged)
        order = np.lexsort((s, imp))
        s_sorted, imp_sorted = s[order], imp[order]
        p = np.arange(len(s)) - offsets[:-1][imp_sorted] + 1  # 1-based ascending position
        new_group = np.ones(len(s), dtype=bool)
        new_group[1:] = (imp_sorted[1:] != imp_sorted[:-1]) | (s_sorted[1:] != s_sorted[:-1])
        first = np.flatnonzero(new_group)
        last = np.append(first[1:] - 1, len(s) - 1)
        gid = np.cumsum(new_group) - 1
        avg_rank = ((p[first] + p[last]) / 2.0)[gid]
        sum_pos = np.bincount(imp_sorted, weights=y[order] * avg_rank, minlength=n_imp)
        auc_v = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        out["auc"] = np.where((n_pos > 0) & (n_neg > 0), auc_v, np.nan)
    return {m: out[m] for m in METRIC_NAMES}


def to_flat(
    rows: Iterable[Sequence[float] | NDArray[np.generic]],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """List of per-impression arrays -> (flat values, offsets)."""
    arrays = [np.asarray(r, dtype=np.float64) for r in rows]
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(a) for a in arrays])
    flat = np.concatenate(arrays) if arrays else np.empty(0)
    return flat, offsets


def per_impression(
    labels: Iterable[Sequence[int] | NDArray[np.integer]],
    scores: Iterable[Sequence[float] | NDArray[np.floating]],
) -> dict[str, FloatArray]:
    """Metric arrays, one value per impression (NaN where undefined)."""
    y, offsets = to_flat(labels)
    s, offsets_s = to_flat(scores)
    if not np.array_equal(offsets, offsets_s):
        raise ValueError("labels and scores have different impression lengths")
    return flat_metrics(y, s, offsets)


def mean_metrics(per_imp: dict[str, FloatArray]) -> dict[str, float]:
    """Average over impressions where the metric is defined; also counts exclusions."""
    out: dict[str, float] = {}
    for name, values in per_imp.items():
        ok = ~np.isnan(values)
        out[name] = float(values[ok].mean()) if ok.any() else float("nan")
    out["n_impressions"] = float(len(next(iter(per_imp.values()))))
    out["n_auc_undefined"] = float(np.isnan(per_imp["auc"]).sum())
    return out
