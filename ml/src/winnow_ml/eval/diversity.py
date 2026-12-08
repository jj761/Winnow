"""Diversity of the top of each ranked impression.

* **ILD@k** (intra-list diversity): ``1 - mean pairwise cosine`` of the text embeddings of the
  top ``k`` candidates. Embeddings are unit vectors, so the mean pairwise cosine is
  ``(|sum v|^2 - sum |v|^2) / (n (n - 1))``, computed without forming the pairs.
* **Category coverage@k:** number of distinct categories among the top ``k``.

Impressions with fewer than two candidates are skipped for ILD.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from winnow_ml.eval.metrics import desc_rank

CHUNK_ROWS = 1_000_000


def topk_diversity(
    cand: NDArray[np.int32],
    scores: NDArray[np.floating],
    offsets: NDArray[np.int64],
    emb: NDArray[np.floating],
    category: NDArray[np.integer],
    k: int = 10,
) -> dict[str, float]:
    n_imp = len(offsets) - 1
    imp = np.repeat(np.arange(n_imp), np.diff(offsets))
    top = desc_rank(scores, offsets) <= k
    t_imp, t_item = imp[top], cand[top]  # grouped by impression (flat order is preserved)
    n = np.bincount(t_imp, minlength=n_imp).astype(np.float64)

    dim = emb.shape[1]
    vec_sum = np.zeros((n_imp, dim))
    sq_norm = np.zeros(n_imp)
    for start in range(0, len(t_item), CHUNK_ROWS):
        rows = np.asarray(emb[t_item[start : start + CHUNK_ROWS]], dtype=np.float64)
        ii = t_imp[start : start + CHUNK_ROWS]
        _add_rows(vec_sum, ii, rows)
        sq_norm += np.bincount(ii, weights=(rows * rows).sum(axis=1), minlength=n_imp)
    ok = n >= 2
    mean_cos = ((vec_sum[ok] ** 2).sum(axis=1) - sq_norm[ok]) / (n[ok] * (n[ok] - 1))

    cats = np.unique(t_imp.astype(np.int64) * 1024 + category[t_item].astype(np.int64))
    coverage = np.bincount(cats // 1024, minlength=n_imp)
    return {
        f"ild@{k}": float((1.0 - mean_cos).mean()) if ok.any() else float("nan"),
        f"cat_coverage@{k}": float(coverage[n > 0].mean()) if (n > 0).any() else float("nan"),
    }


def _add_rows(
    target: NDArray[np.float64], idx: NDArray[np.int64], rows: NDArray[np.float64]
) -> None:
    """``target[idx] += rows`` with repeated ``idx`` (sorted, contiguous groups)."""
    starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
    target[idx[starts]] += np.add.reduceat(rows, starts, axis=0)
