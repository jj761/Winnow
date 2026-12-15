"""Offline point-in-time feature builder (`winnow features build`).

Replays every impression in time order through ``InMemoryStateStore`` with the shared
``winnow_core.features.compute`` functions. Impressions with the same timestamp form a group:
features for the whole group are computed first, then the group's events are applied, so a
feature at time ``t`` never sees an event at or after ``t``.

Settings (EVAL_PROTOCOL.md):

* **S:** the training period is replayed as-of. The evaluated split sees the state frozen at its
  start; for test, val's events are applied first (val is the past by then).
* **O:** every split is replayed as-of, the evaluated period included.

Train features are the same in both settings, so they are written once, to ``features/train``.
Users are seeded with their History field (clicks from before the logged period, timestamped at
its start) the first time they appear.

Output, aligned with the flat candidate order of ``eval.data.load_split``:
``data/processed/<ds>/features/{train,S/val,S/test,O/val,O/test}/part-*.parquet`` with columns
``imp_id``, ``pos`` and one float32 column per state feature (NaN = undefined).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from winnow_core.features.compute import (
    apply_impression,
    impression_features,
    pool_snapshot,
    seed_user,
)
from winnow_core.features.inmemory import InMemoryStateStore
from winnow_core.features.spec import (
    KIND_SEED,
    RETAIN_BUCKETS,
    STATE_FEATURE_NAMES,
    STATE_FEATURES,
    WINDOWS,
    bucket_of,
    feature_spec_json,
)
from winnow_core.features.state import StateStore
from winnow_core.text import normalize
from winnow_ml.eval.data import SPLITS, load_split
from winnow_ml.models.category_clf import load_pred_codes
from winnow_ml.util import PeakRSS, write_json

SETTINGS = ("S", "O")
CHUNK_ROWS = 2_000_000
PRUNE_EVERY = WINDOWS["6h"]  # buckets between prunes of stale state

# A sink receives (split, impression index, features of its candidates).
Sink = Callable[[str, int, NDArray[np.float64]], None]


@dataclass
class Impressions:
    """One split in flat layout; impression ``j`` owns ``offsets[j]:offsets[j + 1]``."""

    imp_id: NDArray[np.int64]
    user: NDArray[np.int64]
    time_s: NDArray[np.float64]  # epoch seconds, non-decreasing
    offsets: NDArray[np.int64]
    cand: NDArray[np.integer[Any]]  # int32 on MIND (half the memory); widened per impression
    label: NDArray[np.int8]


class PackedLists(Mapping[int, NDArray[np.int32]]):
    """Read-only ``user -> int32 array`` over one flat array and offsets.

    MIND-large has ~750k users with up to 50 History items each; one small numpy array per user
    (or Python int lists while loading) costs gigabytes, this costs ~4 bytes per item."""

    def __init__(
        self, keys: NDArray[np.int64], offsets: NDArray[np.int64], flat: NDArray[np.int32]
    ) -> None:
        self._row = np.full(int(keys.max()) + 1 if len(keys) else 0, -1, dtype=np.int64)
        self._row[keys] = np.arange(len(keys))
        self._keys, self._off, self._flat = keys, offsets, flat

    def _r(self, key: object) -> int:
        if isinstance(key, int | np.integer) and 0 <= int(key) < len(self._row):
            return int(self._row[int(key)])
        return -1

    def __getitem__(self, key: int) -> NDArray[np.int32]:
        r = self._r(key)
        if r < 0:
            raise KeyError(key)
        return self._flat[self._off[r] : self._off[r + 1]]

    def __contains__(self, key: object) -> bool:
        return self._r(key) >= 0

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> Iterator[int]:
        return (int(k) for k in self._keys)


class DenseInts(Mapping[int, int]):
    """Read-only ``user -> int`` backed by arrays (see ``PackedLists``)."""

    def __init__(self, keys: NDArray[np.int64], values: NDArray[np.int64]) -> None:
        self._inner = PackedLists(
            keys, np.arange(len(keys) + 1, dtype=np.int64), values.astype(np.int32)
        )

    def __getitem__(self, key: int) -> int:
        return int(self._inner[key][0])

    def __contains__(self, key: object) -> bool:
        return key in self._inner

    def __len__(self) -> int:
        return len(self._inner)

    def __iter__(self) -> Iterator[int]:
        return iter(self._inner)


@dataclass
class World:
    """Everything the replay reads."""

    aids: NDArray[np.int64]
    cat: NDArray[np.int64]
    sub: NDArray[np.int64]
    first_seen: NDArray[np.float64]
    title_len: NDArray[np.float64]
    hist_items: Mapping[int, NDArray[np.integer[Any]]]  # user -> pre-period clicks, oldest first
    hist_len: Mapping[int, int]  # user -> full History length (items keep the newest 50)
    period_start: float
    splits: dict[str, Impressions]


def phases(setting: str, train: bool) -> list[tuple[str, bool, bool]]:
    """(split, compute features, apply events) in replay order."""
    if setting == "S":
        return [
            ("train", train, True),
            ("val", True, False),
            ("val", False, True),
            ("test", True, False),
        ]
    if setting == "O":
        return [("train", train, True), ("val", True, True), ("test", True, True)]
    raise ValueError(f"unknown setting {setting!r}; expected one of {SETTINGS}")


def _groups(t: NDArray[np.float64]) -> Iterator[tuple[int, int]]:
    if len(t) == 0:
        return
    starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
    ends = np.r_[starts[1:], len(t)]
    yield from zip(starts.tolist(), ends.tolist(), strict=True)


def replay(
    world: World,
    setting: str,
    emb: NDArray[np.floating],
    sink: Sink,
    store: StateStore | None = None,
    train: bool = True,
    log: Callable[[str], None] | None = None,
    feature_cands: Callable[[str, int], NDArray[np.int64] | None] | None = None,
    variants: Callable[[int], Sequence[tuple[int, list[int], int]]] | None = None,
    variant_sink: Callable[[str, int, int, NDArray[np.float64]], None] | None = None,
) -> StateStore:
    """Replay ``world`` and send every computed feature block to ``sink``.

    ``feature_cands(split, j)``, if given, chooses the articles whose features are computed at
    impression ``j`` (``None`` skips the impression); events are still applied for the
    impression's own candidates. End-to-end evaluation uses it to featurize retrieved articles.

    ``variants(u)`` lists virtual users ``(id, history items oldest first, history length)``
    seeded together with real user ``u`` (same moment, same period start); at each impression
    of ``u`` the features of its own candidates are also computed for every virtual user and
    sent to ``variant_sink(split, j, virtual id, features)``. Virtual users never receive
    events, so this is exact only for users without events before the computed impressions
    (cold-start curves use it for users first seen in the evaluated split)."""
    st: StateStore = store if store is not None else InMemoryStateStore()
    st.put_articles(
        world.aids.tolist(),
        world.cat.tolist(),
        world.sub.tolist(),
        world.first_seen.tolist(),
        world.title_len.tolist(),
    )
    seeded: set[int] = set()
    next_prune: int | None = None
    for split, compute, apply in phases(setting, train):
        imps = world.splits.get(split)
        if imps is None or not (compute or apply):
            continue
        t0 = time.perf_counter()
        off, cand, label, users, times = imps.offsets, imps.cand, imps.label, imps.user, imps.time_s
        pool_bucket, pool = None, np.zeros(0, dtype=np.int64)
        last_log = t0
        for g0, g1 in _groups(times):
            if log and time.perf_counter() - last_log > 120:
                last_log = time.perf_counter()
                rate = g0 / max(last_log - t0, 1e-9)
                log(f"  [{split}] {g0:,}/{len(times):,} impressions, {rate:,.0f}/s")
            now = float(times[g0])
            b = bucket_of(now)
            for j in range(g0, g1):
                u = int(users[j])
                if u not in seeded:
                    seeded.add(u)
                    items = world.hist_items.get(u)
                    if items is not None and len(items):
                        seed_user(
                            st, u, items.tolist(), world.period_start, KIND_SEED, world.hist_len[u]
                        )
                    for vid, v_items, v_len in variants(u) if variants is not None else ():
                        if v_items:
                            seed_user(st, vid, v_items, world.period_start, KIND_SEED, v_len)
            if compute:
                if pool_bucket != b:
                    pool, pool_bucket = pool_snapshot(st, b), b
                for j in range(g0, g1):
                    own = cand[off[j] : off[j + 1]].astype(np.int64)
                    c = own if feature_cands is None else feature_cands(split, j)
                    if c is not None:
                        sink(split, j, impression_features(st, int(users[j]), c, now, emb, pool))
                    if variants is not None and variant_sink is not None:
                        for vid, _, _ in variants(int(users[j])):
                            variant_sink(
                                split, j, vid, impression_features(st, vid, own, now, emb, pool)
                            )
            if apply:
                for j in range(g0, g1):
                    lo, hi = off[j], off[j + 1]
                    apply_impression(
                        st, int(users[j]), cand[lo:hi].astype(np.int64), label[lo:hi] == 1, now
                    )
                if next_prune is None:
                    next_prune = b + PRUNE_EVERY
                elif b >= next_prune:
                    st.prune(b - RETAIN_BUCKETS)
                    next_prune = b + PRUNE_EVERY
        if log:
            what = "+".join(x for x, on in (("features", compute), ("events", apply)) if on)
            log(
                f"  [{split}] {what}: {len(imps.imp_id):,} impressions in {time.perf_counter() - t0:.0f}s"
            )
    return st


# ---------------------------------------------------------------------- loading MIND
def _epoch_seconds(t: NDArray[np.datetime64]) -> NDArray[np.float64]:
    return t.astype("datetime64[us]").astype(np.int64) / 1e6


def load_world(processed: Path, splits: tuple[str, ...] = SPLITS) -> World:
    news = pl.read_parquet(processed / "news.parquet", columns=["news_idx", "title", "first_seen"])
    aids = news["news_idx"].to_numpy().astype(np.int64)
    cat_codes, sub_codes, _ = load_pred_codes(processed)
    first = news["first_seen"].dt.replace_time_zone(None).to_numpy()
    first_s = np.where(
        np.isnat(first),
        np.nan,
        _epoch_seconds(np.where(np.isnat(first), np.datetime64(0, "us"), first)),
    )
    title_len = np.array(
        [len(normalize(t or "").split()) for t in news["title"].to_list()], dtype=np.float64
    )

    hist = (
        pl.read_parquet(
            processed / "history.parquet", columns=["user_idx", "src", "hist_len", "hist_idx"]
        )
        .with_columns(pl.col("hist_idx").list.drop_nulls())
        .with_columns(rank=pl.when(pl.col("src") == "train").then(0).otherwise(1))
        .sort("user_idx", "rank")
        .unique("user_idx", keep="first", maintain_order=True)
    )
    users = hist["user_idx"].to_numpy().astype(np.int64)
    lens = hist["hist_idx"].list.len().to_numpy().astype(np.int64)
    # Empty lists explode to one null each; every other null was dropped above.
    flat = hist["hist_idx"].explode().drop_nulls().to_numpy().astype(np.int32)
    if len(flat) != int(lens.sum()):
        raise ValueError("history lists did not flatten cleanly")
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    hist_items = PackedLists(users, offsets, flat)
    hist_len = DenseInts(users, hist["hist_len"].to_numpy().astype(np.int64))
    del hist

    out: dict[str, Impressions] = {}
    for split in splits:
        sd = load_split(processed, split)
        t = _epoch_seconds(sd.time)
        if np.any(np.diff(t) < 0):
            raise ValueError(f"{split} impressions are not in time order")
        out[split] = Impressions(
            sd.imp_id,
            sd.user_idx.astype(np.int64),
            t,
            sd.offsets,
            sd.cand.astype(np.int32, copy=False),
            sd.label,
        )
    period_start = min(float(v.time_s[0]) for v in out.values() if len(v.time_s))
    return World(
        aids=aids,
        cat=cat_codes[aids].astype(np.int64),
        sub=sub_codes[aids].astype(np.int64),
        first_seen=first_s,
        title_len=title_len,
        hist_items=hist_items,
        hist_len=hist_len,
        period_start=period_start,
        splits=out,
    )


# ---------------------------------------------------------------------- writing
class _SplitWriter:
    def __init__(self, out_dir: Path, imps: Impressions) -> None:
        self.dir = out_dir
        self.imps = imps
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("part-*.parquet"):
            old.unlink()
        self.blocks: list[NDArray[np.float64]] = []
        self.first_imp = 0
        self.next_imp = 0
        self.rows = 0
        self.part = 0
        self.n_rows = 0

    def add(self, j: int, feats: NDArray[np.float64]) -> None:
        if j != self.next_imp:
            raise RuntimeError(f"impression {j} out of order (expected {self.next_imp})")
        self.blocks.append(feats)
        self.next_imp += 1
        self.rows += len(feats)
        if self.rows >= CHUNK_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self.blocks:
            return
        x = np.concatenate(self.blocks).astype(np.float32)
        off = self.imps.offsets
        a, b = self.first_imp, self.next_imp
        lengths = np.diff(off[a : b + 1])
        imp_id = np.repeat(self.imps.imp_id[a:b], lengths)
        pos = (np.arange(off[a], off[b]) - np.repeat(off[a:b], lengths)).astype(np.int16)
        cols: dict[str, Any] = {"imp_id": imp_id, "pos": pos}
        cols.update({name: x[:, i] for i, name in enumerate(STATE_FEATURE_NAMES)})
        pl.DataFrame(cols).write_parquet(self.dir / f"part-{self.part:05d}.parquet")
        self.part += 1
        self.n_rows += len(x)
        self.blocks, self.rows, self.first_imp = [], 0, b

    def close(self) -> int:
        self.flush()
        if self.next_imp != len(self.imps.imp_id):
            raise RuntimeError(
                f"{self.dir}: wrote {self.next_imp} of {len(self.imps.imp_id)} impressions"
            )
        return self.n_rows


def features_dir(processed: Path) -> Path:
    return processed / "features"


def split_dir(processed: Path, setting: str, split: str) -> Path:
    base = features_dir(processed)
    return base / "train" if split == "train" else base / setting / split


def build_features(
    processed: Path,
    setting: str,
    emb: NDArray[np.floating],
    rebuild_train: bool = False,
    skip_train: bool = False,
) -> dict[str, Any]:
    """Build one setting's feature tables (and train's, if missing or ``rebuild_train``).

    ``skip_train`` never writes train (its events are still replayed), so a second setting can
    run in parallel with the build that writes train."""
    if rebuild_train and skip_train:
        raise ValueError("rebuild_train and skip_train are exclusive")
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting!r}; expected one of {SETTINGS}")
    t0 = time.perf_counter()
    with PeakRSS() as rss:
        world = load_world(processed)
        print(f"[features] loaded in {time.perf_counter() - t0:.0f}s", flush=True)
        train_done = (features_dir(processed) / "train" / "_SUCCESS").exists()
        do_train = not skip_train and (rebuild_train or not train_done)
        writers = {
            split: _SplitWriter(split_dir(processed, setting, split), imps)
            for split, imps in world.splits.items()
            if split != "train" or do_train
        }

        def sink(split: str, j: int, feats: NDArray[np.float64]) -> None:
            writers[split].add(j, feats)

        emb32 = np.asarray(emb, dtype=np.float32)
        replay(world, setting, emb32, sink, train=do_train, log=lambda m: print(m, flush=True))
        rows = {split: w.close() for split, w in writers.items()}
        for split in rows:
            (split_dir(processed, setting, split) / "_SUCCESS").write_text("", encoding="utf-8")
    manifest = {
        "setting": setting,
        "rows": rows,
        "train_built": do_train,
        "seconds": round(time.perf_counter() - t0, 1),
        "peak_rss_gb": rss.peak_gb,
        "features": list(STATE_FEATURE_NAMES),
    }
    write_json(features_dir(processed) / f"manifest_{setting}.json", manifest)
    write_json(features_dir(processed) / "feature_spec.json", feature_spec_json())
    if do_train:
        manifest["norm"] = write_norm_stats(processed)
    return manifest


# ---------------------------------------------------------------------- normalization
def _transform(x: NDArray[np.float64], kind: str) -> NDArray[np.float64]:
    if kind == "log1p":
        return np.log1p(np.maximum(x, 0.0))
    if kind == "none":
        return x
    raise ValueError(f"unknown transform {kind!r}")


def norm_stats(train_dir: Path) -> dict[str, dict[str, float | str]]:
    """Per feature: transform, then mean and std over the train table's defined values."""
    sums = {f.name: [0.0, 0.0, 0] for f in STATE_FEATURES}
    n_rows = 0
    for part in sorted(train_dir.glob("part-*.parquet")):
        df = pl.read_parquet(part, columns=list(STATE_FEATURE_NAMES))
        n_rows += df.height
        for f in STATE_FEATURES:
            x = _transform(df[f.name].to_numpy().astype(np.float64), f.transform)
            x = x[~np.isnan(x)]
            acc = sums[f.name]
            acc[0] += float(x.sum())
            acc[1] += float((x * x).sum())
            acc[2] += len(x)
    out: dict[str, dict[str, float | str]] = {}
    for f in STATE_FEATURES:
        s, ss, n = sums[f.name]
        mean = s / n if n else 0.0
        var = max(ss / n - mean * mean, 0.0) if n else 0.0
        out[f.name] = {
            "transform": f.transform,
            "mean": mean,
            "std": float(np.sqrt(var)) or 1.0,
            "default": f.default,
            "nan_rate": 1.0 - n / n_rows if n_rows else 1.0,
        }
    return out


def write_norm_stats(processed: Path) -> dict[str, dict[str, float | str]]:
    stats = norm_stats(features_dir(processed) / "train")
    write_json(features_dir(processed) / "norm.json", stats)
    return stats


def read_features(processed: Path, setting: str, split: str) -> pl.DataFrame:
    d = split_dir(processed, setting, split)
    if not (d / "_SUCCESS").exists():
        raise FileNotFoundError(f"no complete feature table at {d}; run `winnow features build`")
    return pl.read_parquet(sorted(d.glob("part-*.parquet")))


def summary(processed: Path, setting: str, split: str) -> dict[str, dict[str, float]]:
    """Mean and NaN share of every feature in one table (for the results JSON)."""
    df = read_features(processed, setting, split)
    out: dict[str, dict[str, float]] = {}
    for name in STATE_FEATURE_NAMES:
        x = df[name].to_numpy().astype(np.float64)
        ok = ~np.isnan(x)
        out[name] = {
            "mean": float(x[ok].mean()) if ok.any() else float("nan"),
            "nan_rate": float(1 - ok.mean()),
        }
    return out
