"""Near-duplicate removal: the same story from several outlets should appear once."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

DUP_THRESHOLD = 0.92


def dedupe(
    scores: NDArray[np.floating],
    emb: NDArray[np.floating],
    threshold: float = DUP_THRESHOLD,
) -> NDArray[np.intp]:
    """Indices of the items kept, in descending score order (ties keep input order).

    Items are visited from the highest score down; an item is dropped when its cosine with an
    already kept item is above ``threshold``. ``emb`` rows must be unit vectors.
    """
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    if len(order) == 0:
        return order
    e = np.asarray(emb, dtype=np.float64)[order]
    sims = e @ e.T
    kept = np.zeros(len(order), dtype=bool)
    for i in range(len(order)):
        if not (sims[i, kept] > threshold).any():
            kept[i] = True
    return order[kept]
