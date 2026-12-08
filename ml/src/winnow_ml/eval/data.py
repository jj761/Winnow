"""Evaluation inputs loaded once per split, in a flat numpy layout.

Impression ``j`` owns the flat candidate slice ``offsets[j]:offsets[j + 1]`` of ``cand`` and
``label``. Impressions are in ``imp_id`` order, which is time order.

Which history file a split uses: ``train`` and ``val`` read the train file's History field,
``test`` reads the test file's (MIND gives one history per user per file).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

SPLITS = ("train", "val", "test")


def history_src(split: str) -> str:
    return "test" if split == "test" else "train"


def past_splits(split: str) -> tuple[str, ...]:
    """Splits that lie strictly before ``split`` in time (its "training period")."""
    return SPLITS[: SPLITS.index(split)]


@dataclass
class SplitData:
    processed: Path
    split: str
    imp_id: NDArray[np.int64]
    user_idx: NDArray[np.int32]
    time: NDArray[np.datetime64]  # datetime64[us], UTC
    offsets: NDArray[np.int64]
    cand: NDArray[np.int32]
    label: NDArray[np.int8]
    _cache: dict[str, object] = field(default_factory=dict, repr=False)

    @property
    def n_imp(self) -> int:
        return len(self.imp_id)

    @cached_property
    def imp_of_cand(self) -> NDArray[np.int64]:
        return np.repeat(np.arange(self.n_imp), np.diff(self.offsets))

    @cached_property
    def user_of_cand(self) -> NDArray[np.int32]:
        return self.user_idx[self.imp_of_cand]

    @cached_property
    def date(self) -> NDArray[np.datetime64]:
        return self.time.astype("datetime64[D]")


def load_split(processed: Path, split: str) -> SplitData:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    imps = (
        pl.scan_parquet(processed / "impressions.parquet")
        .filter(pl.col("split") == split)
        .select("imp_id", "user_idx", "time", "cand_idx", "label")
        .sort("imp_id")
        .collect()
    )
    lengths = imps["cand_idx"].list.len().to_numpy().astype(np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    return SplitData(
        processed=processed,
        split=split,
        imp_id=imps["imp_id"].to_numpy(),
        user_idx=imps["user_idx"].to_numpy(),
        time=imps["time"].dt.replace_time_zone(None).to_numpy(),
        offsets=offsets,
        cand=imps["cand_idx"].explode().to_numpy().astype(np.int32),
        label=imps["label"].explode().to_numpy().astype(np.int8),
    )


def n_news_rows(processed: Path) -> int:
    """Rows of any per-article array: max ``news_idx`` + 1 (row 0 is padding)."""
    return (
        int(
            pl.scan_parquet(processed / "news.parquet")
            .select(pl.col("news_idx").max())
            .collect()
            .item()
        )
        + 1
    )


def n_users(processed: Path) -> int:
    return int(pl.scan_parquet(processed / "users.parquet").select(pl.len()).collect().item())


def seen_mask(processed: Path, splits: tuple[str, ...] = ("train",)) -> NDArray[np.bool_]:
    """Boolean mask over ``news_idx``: True if the article appears as a candidate in an
    impression of ``splits`` or in a train-file history. With the default this is the "seen in
    train" definition `winnow data validate` uses."""
    cands = (
        pl.scan_parquet(processed / "impressions.parquet")
        .filter(pl.col("split").is_in(list(splits)))
        .select(pl.col("cand_idx").explode())
    )
    hist = (
        pl.scan_parquet(processed / "history.parquet")
        .filter(pl.col("src") == "train")
        .select(pl.col("hist_idx").explode().alias("cand_idx"))
    )
    ids = pl.concat([cands, hist]).drop_nulls().unique().collect()["cand_idx"].to_numpy()
    mask = np.zeros(n_news_rows(processed), dtype=np.bool_)
    mask[ids] = True
    return mask


@dataclass(frozen=True)
class NewsMeta:
    category: NDArray[np.int16]  # code per news_idx; -1 for the padding row
    category_names: tuple[str, ...]
    first_seen_day: NDArray[np.datetime64]  # datetime64[D]; NaT if never shown in an impression


def news_meta(processed: Path) -> NewsMeta:
    news = pl.read_parquet(
        processed / "news.parquet", columns=["news_idx", "category", "first_seen"]
    )
    names = tuple(sorted(news["category"].unique().to_list()))
    code = {c: i for i, c in enumerate(names)}
    n_rows = int(news["news_idx"].max()) + 1  # type: ignore[arg-type]
    idx = news["news_idx"].to_numpy()
    cat = np.full(n_rows, -1, dtype=np.int16)
    cat[idx] = np.array([code[c] for c in news["category"].to_list()], dtype=np.int16)
    first = np.full(n_rows, np.datetime64("NaT", "D"), dtype="datetime64[D]")
    first[idx] = news["first_seen"].dt.replace_time_zone(None).to_numpy().astype("datetime64[D]")
    return NewsMeta(cat, names, first)


@dataclass(frozen=True)
class Histories:
    """Flat History field for one raw file: user ``u``'s clicks (oldest first, newest 50) are
    ``items[offsets[row[u]]:offsets[row[u] + 1]]``; ``row[u] == -1`` if the user has none."""

    row: NDArray[np.int64]
    offsets: NDArray[np.int64]
    items: NDArray[np.int32]

    def of(self, user: int) -> NDArray[np.int32]:
        r = int(self.row[user])
        if r < 0:
            return np.empty(0, dtype=np.int32)
        return self.items[self.offsets[r] : self.offsets[r + 1]]


def load_histories(processed: Path, src: str) -> Histories:
    hist = (
        pl.scan_parquet(processed / "history.parquet")
        .filter(pl.col("src") == src)
        .select("user_idx", pl.col("hist_idx").list.drop_nulls())
        .sort("user_idx")
        .collect()
    )
    lengths = hist["hist_idx"].list.len().to_numpy().astype(np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    row = np.full(n_users(processed), -1, dtype=np.int64)
    row[hist["user_idx"].to_numpy()] = np.arange(hist.height)
    items = hist["hist_idx"].explode().drop_nulls().to_numpy().astype(np.int32)
    return Histories(row, offsets, items)


def load_pools(processed: Path, split: str) -> dict[np.datetime64, NDArray[np.int32]]:
    """Day pools of ``split``: every article shown in that day's impressions."""
    pools = pl.read_parquet(processed / "pools.parquet").filter(pl.col("split") == split)
    return {
        np.datetime64(d, "D"): np.asarray(p, dtype=np.int32)
        for d, p in zip(pools["date"].to_list(), pools["pool"].to_list(), strict=True)
    }


def corpus_for_day(meta: NewsMeta, day: np.datetime64) -> NDArray[np.int32]:
    """The full corpus as of the end of ``day``: articles first shown on or before that day,
    plus articles that only ever appear in histories (older articles, never shown)."""
    fs = meta.first_seen_day
    ok = np.isnat(fs) | (fs <= day)
    ok[0] = False  # padding row
    return np.flatnonzero(ok).astype(np.int32)
