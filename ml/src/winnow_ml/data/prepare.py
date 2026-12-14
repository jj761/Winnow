"""`winnow data prepare`: MIND TSV -> typed parquet tables.

Outputs in ``data/processed/<dataset>/``:

* ``news.parquet``         news_idx (int32, 1-based; 0 = padding), news_id, category,
                           subcategory, title, abstract, first_seen
* ``users.parquet``        user_idx (int32, 0-based), user_id
* ``impressions.parquet``  imp_id (int64, global, time-ordered), orig_imp_id, src, user_idx,
                           time (UTC), split, cand_idx list[int32], label list[int8]
* ``history.parquet``      user_idx, src, hist_idx list[int32] (newest 50), hist_len (full)
* ``events/part-*.parquet`` one row per (impression, candidate): imp_id, user_idx, time,
                           split, news_idx, label, pos. Parts are in time order; concatenated
                           they are sorted by (time, imp_id). Written chunk by chunk so
                           MIND-large (~80M rows) is never exploded in memory at once.
* ``pools.parquet``        split, date, pool list[int32]: articles shown that day (the
                           "day pool" used for retrieval evaluation)
* ``manifest.json``        counts, date ranges, timings, peak RSS

Splits: the train file's last calendar day becomes ``val``, its earlier days ``train``, and
the test file (MIND ``dev``) becomes ``test``. Times are naive in MIND; we treat them as UTC
(DECISIONS.md). ``src`` records which raw file a row came from (``train`` / ``test``).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from winnow_ml.data.datasets import DatasetSpec
from winnow_ml.util import PeakRSS, timed, write_json

HISTORY_CAP = 50
EVENTS_CHUNK_IMPRESSIONS = 100_000
MIND_TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"

NEWS_COLUMNS = [
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
]
BEHAVIOR_COLUMNS = ["orig_imp_id", "user_id", "time_str", "history", "impressions"]


def _scan_tsv(path: Path, columns: list[str]) -> pl.LazyFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    return pl.scan_csv(
        path,
        separator="\t",
        has_header=False,
        quote_char=None,
        schema=dict.fromkeys(columns, pl.String),
        empty_string_is_null=False,  # empty history/abstract stays "" (handled downstream)
    )


def read_news(spec: DatasetSpec) -> pl.DataFrame:
    """Union of both files' news.tsv (train file wins on duplicates), dense 1-based ids."""
    frames = [
        _scan_tsv(d / "news.tsv", NEWS_COLUMNS).with_columns(pl.lit(i).alias("_file"))
        for i, d in enumerate((spec.train_dir, spec.test_dir))
    ]
    news = (
        pl.concat(frames)
        .sort("_file")
        .unique("news_id", keep="first", maintain_order=True)
        .sort("news_id")
        .select("news_id", "category", "subcategory", "title", "abstract")
        .collect()
    )
    return news.with_columns(
        pl.int_range(1, pl.len() + 1, dtype=pl.Int32).alias("news_idx")
    ).select("news_idx", "news_id", "category", "subcategory", "title", "abstract")


def _split_ids(col: str) -> pl.Expr:
    """'N1 N2 N3' -> ['N1','N2','N3'] (empty/null -> [])."""
    return (
        pl.col(col)
        .fill_null("")
        .str.strip_chars()
        .str.split(" ")
        .list.eval(pl.element().filter(pl.element() != ""))
    )


def _parse_behaviors(path: Path, src: str) -> pl.LazyFrame:
    return _scan_tsv(path, BEHAVIOR_COLUMNS).select(
        pl.col("orig_imp_id").cast(pl.Int64),
        pl.lit(src).alias("src"),
        pl.col("user_id"),
        pl.col("time_str")
        .str.strptime(pl.Datetime("us"), MIND_TIME_FORMAT)
        .dt.replace_time_zone("UTC")
        .alias("time"),
        pl.col("history").fill_null("").str.strip_chars().alias("history_raw"),
        _split_ids("history").alias("hist_ids"),
        _split_ids("impressions").alias("imp_tokens"),
    )


def _map_ids(col: str, news: pl.DataFrame) -> pl.Expr:
    """List of news_id strings -> list of int32 news_idx. Unknown ids become null
    (counted and rejected by `winnow data validate`)."""
    return pl.col(col).list.eval(
        pl.element().replace_strict(
            old=news["news_id"], new=news["news_idx"], default=None, return_dtype=pl.Int32
        )
    )


@dataclass
class PrepareResult:
    out_dir: Path
    manifest: dict[str, object]


def prepare(spec: DatasetSpec, out_dir: Path | None = None) -> PrepareResult:
    out = out_dir or spec.processed_dir
    if out.exists():
        shutil.rmtree(out)
    (out / "events").mkdir(parents=True)
    timings: dict[str, float] = {}

    with PeakRSS() as rss:
        print(f"[prepare] {spec.name} -> {out}", flush=True)
        with timed("news", timings):
            news = read_news(spec)

        with timed("behaviors", timings):
            raw = pl.concat(
                [
                    _parse_behaviors(spec.train_dir / "behaviors.tsv", "train"),
                    _parse_behaviors(spec.test_dir / "behaviors.tsv", "test"),
                ]
            ).collect()

        with timed("users", timings):
            users = (
                raw.select("user_id")
                .unique()
                .sort("user_id")
                .with_columns(pl.int_range(0, pl.len(), dtype=pl.Int32).alias("user_idx"))
            )
            raw = raw.join(users, on="user_id", how="left")

        with timed("impressions", timings):
            last_train_day = raw.filter(pl.col("src") == "train")["time"].dt.date().max()
            imps = (
                raw.with_columns(
                    pl.when(pl.col("src") == "test")
                    .then(pl.lit("test"))
                    .when(pl.col("time").dt.date() == last_train_day)
                    .then(pl.lit("val"))
                    .otherwise(pl.lit("train"))
                    .alias("split"),
                    pl.col("imp_tokens")
                    .list.eval(pl.element().str.split("-").list.first())
                    .alias("cand_ids"),
                    pl.col("imp_tokens")
                    .list.eval(
                        pl.element().str.split("-").list.get(1, null_on_oob=True).cast(pl.Int8)
                    )
                    .alias("label"),
                )
                .with_columns(_map_ids("cand_ids", news).alias("cand_idx"))
                .sort(["time", "src", "orig_imp_id"], descending=[False, True, False])
                .with_columns(pl.int_range(0, pl.len(), dtype=pl.Int64).alias("imp_id"))
            )
            imps.select(
                "imp_id",
                "orig_imp_id",
                "src",
                "user_idx",
                "time",
                "split",
                "cand_idx",
                "label",
            ).write_parquet(out / "impressions.parquet")

        with timed("history", timings):
            history = (
                imps.group_by(["user_idx", "src"], maintain_order=True)
                .agg(
                    pl.col("history_raw").n_unique().alias("n_variants"),
                    pl.col("hist_ids").first(),
                )
                .with_columns(_map_ids("hist_ids", news).alias("hist_full"))
                .select(
                    "user_idx",
                    "src",
                    "n_variants",
                    pl.col("hist_full").list.len().cast(pl.Int32).alias("hist_len"),
                    pl.col("hist_full").list.tail(HISTORY_CAP).alias("hist_idx"),
                    pl.col("hist_full")
                    .list.eval(pl.element().is_null())
                    .list.sum()
                    .alias("n_unknown"),
                )
                .sort(["user_idx", "src"])
            )
            history.write_parquet(out / "history.parquet")

        with timed("events", timings):
            slim = imps.select("imp_id", "user_idx", "time", "split", "cand_idx", "label")
            del raw, imps
            n_parts = 0
            for start in range(0, slim.height, EVENTS_CHUNK_IMPRESSIONS):
                chunk = slim.slice(start, EVENTS_CHUNK_IMPRESSIONS)
                (
                    chunk.with_columns(
                        pl.int_ranges(0, pl.col("cand_idx").list.len(), dtype=pl.Int16).alias("pos")
                    )
                    .explode(["cand_idx", "label", "pos"])
                    .rename({"cand_idx": "news_idx"})
                    .write_parquet(out / "events" / f"part-{n_parts:05d}.parquet")
                )
                n_parts += 1

        events = pl.scan_parquet(out / "events" / "*.parquet")

        with timed("first_seen+pools", timings):
            first_seen = events.group_by("news_idx").agg(pl.col("time").min().alias("first_seen"))
            news = news.join(first_seen.collect(), on="news_idx", how="left").sort("news_idx")
            news.write_parquet(out / "news.parquet")
            pools = (
                events.group_by(["split", pl.col("time").dt.date().alias("date")])
                .agg(pl.col("news_idx").unique().sort().alias("pool"))
                .sort(["date", "split"])
                .collect()
            )
            pools.write_parquet(out / "pools.parquet")
            users.write_parquet(out / "users.parquet")

        counts = (
            pl.scan_parquet(out / "impressions.parquet")
            .group_by("split")
            .agg(
                pl.len().alias("impressions"),
                pl.col("user_idx").n_unique().alias("users"),
                pl.col("time").min().alias("time_min"),
                pl.col("time").max().alias("time_max"),
            )
            .sort("time_min")
            .collect()
        )
        n_events = events.select(pl.len()).collect().item()

    manifest: dict[str, object] = {
        "dataset": spec.name,
        "news": news.height,
        "users": users.height,
        "events": n_events,
        "event_parts": n_parts,
        "splits": counts.to_dicts(),
        "last_train_day_is_val": str(last_train_day),
        "timings_s": timings,
        "peak_rss_gb": round(rss.peak_gb, 2),
    }
    write_json(out / "manifest.json", manifest)
    print(f"[prepare] done: {n_events:,} events, peak RSS {rss.peak_gb:.2f} GB", flush=True)
    return PrepareResult(out, manifest)
