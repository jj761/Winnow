"""Retrieval evaluation: Recall@K of clicked articles.

For each impression, each clicked article is ranked among a whole item set for that user:

* the **day pool**: every article shown in any impression that day;
* the **corpus**: every article known by the end of that day (first shown on or before it,
  or seen only in histories).

``Recall@K`` of an impression is the share of its clicked articles ranked in the top ``K``;
the reported value is the mean over impressions. Ties are broken by a fixed, seeded random
order of the articles, so a model that gives many articles the same score (popularity) gets
a random order among them, not a lucky one.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from winnow_ml.eval.data import NewsMeta, SplitData, corpus_for_day, load_pools

KS = (10, 50, 100, 200, 500)
USER_CHUNK = 256
PAIR_CHUNK = 256


class ItemScorer(Protocol):
    """Scores whole item sets for users (used for retrieval)."""

    personalized: bool

    def score(self, users: NDArray[np.int32], items: NDArray[np.int32]) -> NDArray[np.float32]:
        """Shape ``(len(users), len(items))``. A non-personalized scorer is called with one
        user and its row is used for everyone."""
        ...


def tiebreak_order(n_rows: int, seed: int = 0) -> NDArray[np.int64]:
    return np.random.default_rng(seed).permutation(n_rows).astype(np.int64)


def click_ranks(
    scorer: ItemScorer,
    users: NDArray[np.int32],
    items: NDArray[np.int32],
    item_set: NDArray[np.int32],
    tiebreak: NDArray[np.int64],
) -> NDArray[np.int64]:
    """0-based rank of each ``(user, item)`` click among ``item_set`` for that user: the
    number of items with a higher score, plus tied items that come first in ``tiebreak``."""
    col_of = np.full(len(tiebreak), -1, dtype=np.int64)
    col_of[item_set] = np.arange(len(item_set))
    cols = col_of[items]
    if (cols < 0).any():
        raise ValueError("clicked item missing from the item set")
    tb = tiebreak[item_set]
    if not scorer.personalized:
        s = np.asarray(scorer.score(users[:1], item_set)[0], dtype=np.float64)
        order = np.lexsort((tb, -s))
        rank_of_col = np.empty(len(item_set), dtype=np.int64)
        rank_of_col[order] = np.arange(len(item_set))
        return rank_of_col[cols]

    uniq, inv = np.unique(users, return_inverse=True)
    by_user = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[by_user], np.arange(0, len(uniq) + USER_CHUNK, USER_CHUNK))
    ranks = np.empty(len(users), dtype=np.int64)
    for c, start in enumerate(range(0, len(uniq), USER_CHUNK)):
        scores = scorer.score(uniq[start : start + USER_CHUNK], item_set)
        pairs = by_user[bounds[c] : bounds[c + 1]]
        for p0 in range(0, len(pairs), PAIR_CHUNK):
            p = pairs[p0 : p0 + PAIR_CHUNK]
            rows = scores[inv[p] - start]
            sc = rows[np.arange(len(p)), cols[p]][:, None]
            ranks[p] = np.count_nonzero(rows > sc, axis=1)
            tied = np.flatnonzero(np.count_nonzero(rows == sc, axis=1) > 1)
            if len(tied):  # only rows with ties pay for the tie-break pass
                t_rows, t_sc = rows[tied], sc[tied]
                ahead = (t_rows == t_sc) & (tb[None, :] < tb[cols[p[tied]]][:, None])
                ranks[p[tied]] += np.count_nonzero(ahead, axis=1)
    return ranks


def evaluate_retrieval(
    split: SplitData,
    scorer: ItemScorer,
    meta: NewsMeta,
    ks: tuple[int, ...] = KS,
    seed: int = 0,
    sets: tuple[str, ...] = ("pool", "corpus"),
) -> dict[str, float]:
    """Recall@K per item set (``sets`` picks a subset, e.g. the cheap day pool for early
    stopping)."""
    pools = load_pools(split.processed, split.split)
    tiebreak = tiebreak_order(len(meta.category), seed)
    clicked = split.label == 1
    imp_all = split.imp_of_cand
    out: dict[str, float] = {}
    hits: dict[str, list[NDArray[np.float64]]] = {}
    per_imp_n: list[NDArray[np.float64]] = []
    sizes: dict[str, list[tuple[int, int]]] = {name: [] for name in sets}
    for day in np.unique(split.date):
        on_day = clicked & (split.date[imp_all] == day)
        users = split.user_of_cand[on_day]
        items = split.cand[on_day]
        imp = imp_all[on_day]
        n_imp = split.n_imp
        n_clicks = np.bincount(imp, minlength=n_imp).astype(np.float64)
        per_imp_n.append(n_clicks)
        for name in sets:
            item_set = pools[day] if name == "pool" else corpus_for_day(meta, day)
            ranks = click_ranks(scorer, users, items, item_set, tiebreak)
            n_day_imps = int((n_clicks > 0).sum())
            sizes[name].append((len(item_set), n_day_imps))
            for k in ks:
                key = f"{name}/recall@{k}"
                hits.setdefault(key, []).append(
                    np.bincount(imp, weights=(ranks < k).astype(np.float64), minlength=n_imp)
                )
    n_total = np.sum(per_imp_n, axis=0)
    has_click = n_total > 0
    for key, parts in hits.items():
        out[key] = float((np.sum(parts, axis=0)[has_click] / n_total[has_click]).mean())
    for name, rows in sizes.items():
        w = np.array([n for _, n in rows], dtype=np.float64)
        out[f"{name}/size"] = float(np.average([s for s, _ in rows], weights=w))
    out["n_impressions"] = float(has_click.sum())
    return out
