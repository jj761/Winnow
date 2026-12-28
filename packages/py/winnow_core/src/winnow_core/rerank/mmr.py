"""Maximal marginal relevance with a per-block category cap.

At each position the next item maximizes ``lam * score_norm - (1 - lam) * max_cos(item,
selected)``, where ``score_norm`` is the score min-max scaled over the candidates. Only items
whose category still has room in the current block of ``block`` positions (at most ``cap``) are
eligible; when no item fits, the cap is relaxed for that position rather than leaving it empty.
Applying the cap during selection instead of afterwards keeps the cap from undoing MMR's choices.
Category ``-1`` means unknown and is never capped.

Serving can also pass a *reserve*: lower-ranked items that are eligible only when no item of the
main pool fits the cap, chosen by the same MMR value, before the cap is relaxed, so a pool
that holds almost nothing but one category (a reader who just clicked three sports stories)
still gets a mixed page. Scores are scaled over the main pool alone, so the reserve does not
change how MMR weighs the pool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from winnow_core.rerank.dedupe import DUP_THRESHOLD, dedupe


@dataclass(frozen=True)
class RerankConfig:
    lam: float = 0.8
    cap: int = 3
    block: int = 10
    dup_threshold: float = DUP_THRESHOLD
    dedupe: bool = True


def mmr_order(
    scores: NDArray[np.floating],
    emb: NDArray[np.floating],
    categories: NDArray[np.integer],
    lam: float = 0.8,
    n: int | None = None,
    cap: int = 3,
    block: int = 10,
    reserve: NDArray[np.bool_] | None = None,
) -> NDArray[np.intp]:
    """The first ``n`` (default: all) positions as indices into the inputs.

    ``lam = 1`` with a cap that never binds reproduces the descending score order. Items with
    ``reserve`` set are used only to keep the cap (see the module docstring).
    """
    s = np.asarray(scores, dtype=np.float64)
    m = len(s)
    n = m if n is None else min(n, m)
    if n == 0:
        return np.zeros(0, dtype=np.intp)
    spare = np.zeros(m, dtype=bool) if reserve is None else np.asarray(reserve, dtype=bool)
    main = s[~spare] if (~spare).any() else s
    span = main.max() - main.min()
    s_norm = (s - main.min()) / span if span > 0 else np.zeros(m)
    e = np.asarray(emb, dtype=np.float64)
    sims = e @ e.T
    cats = np.asarray(categories, dtype=np.int64)
    known = cats >= 0
    codes = np.zeros(m, dtype=np.int64)
    if known.any():
        codes[known] = np.unique(cats[known], return_inverse=True)[1]
    counts = np.zeros(int(codes.max()) + 1, dtype=np.int64)

    available = np.ones(m, dtype=bool)
    max_sim = np.zeros(m)  # diversity term is 0 until something is selected
    out = np.empty(n, dtype=np.intp)
    for pos in range(n):
        if pos % block == 0:
            counts[:] = 0
        fits = available & ~(known & (counts[codes] >= cap))
        if (fits & ~spare).any():
            eligible = fits & ~spare
        elif fits.any():
            eligible = fits  # nothing in the main pool fits: a reserve item that does
        elif (available & ~spare).any():
            eligible = available & ~spare
        else:
            eligible = available
        value = lam * s_norm - (1.0 - lam) * max_sim
        # Ties go to the higher score, then to the earlier index.
        key = np.where(eligible, value, -np.inf)
        best = np.flatnonzero(key == key.max())
        pick = int(best[np.argmax(s[best])])
        out[pos] = pick
        available[pick] = False
        if known[pick]:
            counts[codes[pick]] += 1
        max_sim = sims[pick] if pos == 0 else np.maximum(max_sim, sims[pick])
    return out


def rerank(
    scores: NDArray[np.floating],
    emb: NDArray[np.floating],
    categories: NDArray[np.integer],
    cfg: RerankConfig | None = None,
    n: int | None = None,
    reserve: NDArray[np.bool_] | None = None,
) -> NDArray[np.intp]:
    """Dedupe, then MMR with the category cap. Returns indices into the inputs of the kept
    items in their new order (at most ``n``). Dropped duplicates are not returned. ``reserve``
    marks items used only to keep the cap (see the module docstring)."""
    cfg = cfg or RerankConfig()
    kept = (
        dedupe(scores, emb, cfg.dup_threshold)
        if cfg.dedupe
        else np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    )
    sub = mmr_order(
        np.asarray(scores)[kept],
        np.asarray(emb)[kept],
        np.asarray(categories)[kept],
        lam=cfg.lam,
        n=n,
        cap=cfg.cap,
        block=cfg.block,
        reserve=None if reserve is None else np.asarray(reserve, dtype=bool)[kept],
    )
    return kept[sub]
