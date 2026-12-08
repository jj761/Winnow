"""`random` baseline: seeded uniform scores, the floor every model must clear."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from winnow_ml.models.baselines.base import BaselineRun, EvalContext


class RandomItemScorer:
    personalized = True

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed + 1_000)

    def score(self, users: NDArray[np.int32], items: NDArray[np.int32]) -> NDArray[np.float32]:
        return self.rng.random((len(users), len(items)), dtype=np.float32)


def run(ctx: EvalContext, seed: int) -> BaselineRun:
    rng = np.random.default_rng(seed)
    return BaselineRun(
        scores=rng.random(len(ctx.split.cand)),
        item_scorer=RandomItemScorer(seed),
        info={"seed": seed},
    )
