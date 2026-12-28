"""Exploration for fresh articles (live serving only).

Positions 4 and 9 of each block of 10 (1-based) are filled by Thompson sampling over fresh
articles: each article's click-through rate has a Beta posterior whose prior is centred on its
category's CTR; one draw per article, the highest draw wins. The probability that the chosen
article would be chosen is estimated with Monte-Carlo draws and logged with the impression, so
off-policy estimates can reweight exploration slots later.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

EXPLORE_SLOTS = (3, 8)  # 0-based positions within a block of 10
FRESH_MAX_AGE_HOURS = 6.0
FRESH_MAX_VIEWS = 50
PRIOR_STRENGTH = 20.0  # pseudo-views behind the category CTR
MC_DRAWS = 100


def is_fresh(age_hours: float, views: int) -> bool:
    return age_hours < FRESH_MAX_AGE_HOURS and views < FRESH_MAX_VIEWS


def beta_params(
    clicks: NDArray[np.integer],
    views: NDArray[np.integer],
    category_ctr: NDArray[np.floating],
    strength: float = PRIOR_STRENGTH,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Posterior Beta(a, b) per article. Clicks are clipped to views."""
    v = np.asarray(views, dtype=np.float64)
    c = np.minimum(np.asarray(clicks, dtype=np.float64), v)
    ctr = np.clip(np.asarray(category_ctr, dtype=np.float64), 1e-4, 1 - 1e-4)
    return ctr * strength + c, (1.0 - ctr) * strength + (v - c)


def thompson_pick(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    rng: np.random.Generator,
    mc_draws: int = MC_DRAWS,
) -> tuple[int, float]:
    """(index of the chosen article, estimated probability that it is chosen).

    The estimate counts the real draw as one of ``mc_draws + 1`` samples, so it is never 0
    for the article that was actually chosen (a logged propensity of 0 would make
    inverse-propensity weights undefined)."""
    if len(a) == 0:
        raise ValueError("no fresh articles to explore")
    draw: NDArray[np.float64] = rng.beta(a, b)
    pick = int(np.argmax(draw))
    sims: NDArray[np.float64] = rng.beta(a[:, None], b[:, None], size=(len(a), mc_draws))
    winners: NDArray[np.intp] = np.argmax(sims, axis=0)
    prob = (int(np.count_nonzero(winners == pick)) + 1) / (mc_draws + 1)
    return pick, prob


def thompson_picks(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    k: int,
    rng: np.random.Generator,
    mc_draws: int = MC_DRAWS,
    groups: NDArray[np.integer] | None = None,
) -> list[tuple[int, float]]:
    """Up to ``k`` successive Thompson picks without replacement, with one Beta draw matrix
    for all of them: column ``j`` is the real draw for pick ``j``, and every column is one
    Monte-Carlo sample for the probabilities. Each probability is that of the chosen article
    winning among the articles still available, estimated as in :func:`thompson_pick` (the
    real draw counts as a sample, so it is never 0).

    With ``groups`` (a category per article; negative means unknown), a pick also takes the
    rest of its group out of the running, so each known category is picked at most once."""
    n = len(a)
    if n == 0:
        raise ValueError("no fresh articles to explore")
    k = min(k, n)
    draws: NDArray[np.float64] = rng.beta(a[:, None], b[:, None], size=(n, k + mc_draws))
    available = np.ones(n, dtype=bool)
    out: list[tuple[int, float]] = []
    grp = None if groups is None else np.asarray(groups, dtype=np.int64)
    for j in range(k):
        if not available.any():
            break
        masked = np.where(available[:, None], draws, -np.inf)
        pick = int(np.argmax(masked[:, j]))
        sims = masked[:, k:]
        winners: NDArray[np.intp] = np.argmax(sims, axis=0)
        prob = (int(np.count_nonzero(winners == pick)) + 1) / (mc_draws + 1)
        out.append((pick, prob))
        available[pick] = False
        if grp is not None and grp[pick] >= 0:
            available[grp == grp[pick]] = False
    return out


def fill_explore_slots(
    order: list[int],
    explore: list[int],
    block: int = 10,
    slots: tuple[int, ...] = EXPLORE_SLOTS,
) -> tuple[list[int], list[bool]]:
    """Insert ``explore`` items (in order) at the exploration slots of ``order``.

    Returns the merged list and a flag per position telling whether it came from exploration.
    Explore items already present in ``order`` are removed from their ranked position first.
    """
    taken = set(explore)
    ranked = [i for i in order if i not in taken]
    out: list[int] = []
    flags: list[bool] = []
    ri = ei = 0
    while ri < len(ranked) or ei < len(explore):
        use_explore = ei < len(explore) and (len(out) % block in slots or ri >= len(ranked))
        if use_explore:
            out.append(explore[ei])
            ei += 1
        else:
            out.append(ranked[ri])
            ri += 1
        flags.append(use_explore)
    return out, flags


def enforce_block_cap(
    merged: list[int],
    flags: list[bool],
    categories: Sequence[int],
    cap: int = 3,
    block: int = 10,
) -> list[int]:
    """Make each block of ``block`` positions hold at most ``cap`` items of one category, after
    exploration has been merged in.

    The re-ranker caps the ranked order, but exploration picks then take fixed slots, which can
    add a fourth item of a category to a block and shifts ranked items across block edges.
    Exploration items (``flags``) never move. For a block over the cap, the lowest-placed ranked
    item of that category swaps with the next ranked item further down whose category still
    has room in the block; with none left, the block is left as it is (the same relaxation as
    the re-ranker's). ``categories[k]`` is the category of ``merged[k]``; negative codes are
    unknown and uncapped. Returns the new order (the flags stay valid by position)."""
    out = list(merged)
    cats = [int(c) for c in categories]
    for start in range(0, len(out), block):
        end = min(start + block, len(out))
        while True:
            counts = Counter(c for c in cats[start:end] if c >= 0)
            over = [c for c, k in counts.items() if k > cap]
            if not over:
                break
            worst = over[0]
            movable = [p for p in range(start, end) if cats[p] == worst and not flags[p]]
            swap = next(
                (
                    r
                    for r in range(end, len(out))
                    if not flags[r] and (cats[r] < 0 or counts.get(cats[r], 0) < cap)
                ),
                None,
            )
            if not movable or swap is None:
                break
            p = movable[-1]
            out[p], out[swap] = out[swap], out[p]
            cats[p], cats[swap] = cats[swap], cats[p]
    return out
