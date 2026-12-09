"""The ``StateStore`` protocol: everything the feature functions read and write.

Two implementations: ``InMemoryStateStore`` (offline replay) and ``RedisStateStore`` (online).
The feature functions in ``compute`` only talk to this protocol, so both backends give
identical features for identical event sequences (tested).

* **Counters:** integer counts in 5-minute buckets, per namespace and key. Keys are ints, strs
  or tuples of those. ``window_counts`` sums buckets ``last - n + 1 .. last`` for each window
  length ``n``.
* **Articles:** static metadata (predicted category codes, first-seen time, title length).
* **Users:** history (newest last, at most ``HIST_MAX``), click count, pseudo flag and the
  decayed category affinities, all decayed to one shared timestamp ``aff_ts``.
"""

from __future__ import annotations

from array import array
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Key = Hashable


def _ints() -> array[int]:
    return array("q")


def _floats() -> array[float]:
    return array("d")


def _kinds() -> array[int]:
    return array("b")


@dataclass
class UserState:
    hist_items: array[int] = field(default_factory=_ints)
    hist_ts: array[float] = field(default_factory=_floats)
    hist_kind: array[int] = field(default_factory=_kinds)
    n_clicks: int = 0
    pseudo: bool = False
    aff: dict[int, float] = field(default_factory=lambda: {})
    aff_ts: float | None = None


@dataclass(frozen=True)
class ArticleBatch:
    """Metadata of a batch of articles; ``known`` is False where the store has no entry."""

    known: NDArray[np.bool_]
    cat: NDArray[np.int64]  # -1 if unknown
    sub: NDArray[np.int64]  # -1 if unknown
    first_seen: NDArray[np.float64]  # epoch seconds, NaN if unknown
    title_len: NDArray[np.float64]  # NaN if unknown


class StateStore(Protocol):
    def put_articles(
        self,
        aids: Sequence[int],
        cat: Sequence[int],
        sub: Sequence[int],
        first_seen: Sequence[float],
        title_len: Sequence[float],
    ) -> None: ...

    def get_articles(self, aids: NDArray[np.int64]) -> ArticleBatch: ...

    def incr(self, ns: str, keys: Sequence[Key], amounts: Sequence[int], bucket: int) -> None: ...

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        """Shape ``(len(keys), len(lengths))``."""
        ...

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        """A superset of the keys with a count in some bucket ``>= first_bucket``."""
        ...

    def prune(self, before_bucket: int) -> None:
        """Forget counts in buckets ``< before_bucket`` (never visible to a later query)."""
        ...

    def get_user(self, uid: Key) -> UserState | None: ...

    def put_user(self, uid: Key, state: UserState) -> None: ...
