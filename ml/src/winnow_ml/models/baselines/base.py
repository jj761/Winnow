"""Shared inputs and the result type for baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from winnow_ml.eval.data import (
    Histories,
    NewsMeta,
    SplitData,
    history_src,
    load_histories,
    load_split,
    news_meta,
    past_splits,
    seen_mask,
)
from winnow_ml.eval.retrieval import ItemScorer


class EvalContext:
    """Everything a baseline may read for one evaluated split, loaded lazily and once."""

    def __init__(
        self,
        processed: Path,
        split: str,
        encoder: str | None = None,
        emb: NDArray[np.floating] | None = None,
    ) -> None:
        self.processed = processed
        self.split_name = split
        self.encoder = encoder
        self._emb = emb

    @cached_property
    def split(self) -> SplitData:
        return load_split(self.processed, self.split_name)

    @cached_property
    def meta(self) -> NewsMeta:
        return news_meta(self.processed)

    @cached_property
    def past(self) -> tuple[str, ...]:
        """Splits before the evaluated one: the training period."""
        return past_splits(self.split_name)

    @cached_property
    def seen(self) -> NDArray[np.bool_]:
        return seen_mask(self.processed, self.past)

    @cached_property
    def histories(self) -> Histories:
        return load_histories(self.processed, history_src(self.split_name))

    @cached_property
    def emb(self) -> NDArray[np.floating]:
        if self._emb is not None:
            return self._emb
        from winnow_ml.data.embed import load_embeddings

        return load_embeddings(self.processed, self.encoder)


@dataclass
class BaselineRun:
    scores: NDArray[np.float64]  # one per candidate of the evaluated split
    item_scorer: ItemScorer | None = None  # for retrieval; None if it does not apply
    probs: NDArray[np.float64] | None = None  # P(click) per candidate, if the model claims one
    info: dict[str, Any] = field(default_factory=dict)
