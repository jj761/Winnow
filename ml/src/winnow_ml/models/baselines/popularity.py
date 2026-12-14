"""`popularity` baselines.

* **popularity-S** (setting S): an article's clicks in the training period (every split
  before the evaluated one). No labels from the evaluated period are used. Articles never
  clicked score 0 and tie; the metrics break ties in MIND's shuffled candidate order.
* **popularity-O** (setting O): the article's click-through rate over the 24 hours strictly
  before the impression, smoothed with a Beta prior:
  ``(clicks_24h + kappa * m) / (shows_24h + kappa)``, where ``m`` is the training-period CTR
  and ``kappa`` the prior strength. Only events with ``time < t`` are counted (impressions
  at the same timestamp are excluded too), so the score never sees its own label. The window
  may include earlier impressions of the evaluated split: this is what a live system knows,
  which is why setting O is reported separately. ``kappa`` is chosen on val from a grid.
  Its score is a click probability, so it is also checked for calibration.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from winnow_ml.models.baselines.base import BaselineRun, EvalContext

WINDOW = timedelta(hours=24)
KAPPA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0)


def train_click_counts(ctx: EvalContext) -> tuple[NDArray[np.float64], float]:
    """Clicks per news_idx over the training period, and that period's CTR."""
    flat = (
        pl.scan_parquet(ctx.processed / "impressions.parquet")
        .filter(pl.col("split").is_in(list(ctx.past)))
        .select(pl.col("cand_idx").explode(), pl.col("label").explode())
        .group_by("cand_idx")
        .agg(pl.col("label").cast(pl.Int64).sum().alias("clicks"), pl.len().alias("shows"))
        .collect()
    )
    counts = np.zeros(len(ctx.meta.category), dtype=np.float64)
    counts[flat["cand_idx"].to_numpy()] = flat["clicks"].to_numpy()
    ctr = float(flat["clicks"].sum()) / float(flat["shows"].sum())
    return counts, ctr


class StaticItemScorer:
    """Same score vector for every user."""

    personalized = False

    def __init__(self, per_item: NDArray[np.float64]) -> None:
        self.per_item = per_item

    def score(self, users: NDArray[np.int32], items: NDArray[np.int32]) -> NDArray[np.float32]:
        return self.per_item[items][None, :].astype(np.float32)


def run_s(ctx: EvalContext) -> BaselineRun:
    counts, ctr = train_click_counts(ctx)
    return BaselineRun(
        scores=counts[ctx.split.cand],
        item_scorer=StaticItemScorer(counts),
        info={"training_splits": list(ctx.past), "training_ctr": ctr},
    )


def windowed_counts(ctx: EvalContext) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per candidate of the evaluated split: clicks and shows of that article in
    ``[t - 24h, t)``, where ``t`` is the impression time."""
    sd = ctx.split
    t_min = sd.time.min().astype("datetime64[us]").item() - WINDOW
    t_max = sd.time.max().astype("datetime64[us]").item()
    events = (
        pl.scan_parquet(ctx.processed / "events" / "*.parquet")
        .with_columns(pl.col("time").dt.replace_time_zone(None))
        .filter((pl.col("time") >= t_min) & (pl.col("time") <= t_max))
        .group_by("news_idx", "time")
        .agg(pl.col("label").cast(pl.Int64).sum().alias("c"), pl.len().cast(pl.Int64).alias("n"))
        .sort("news_idx", "time")
        .with_columns(
            pl.col("c").cum_sum().over("news_idx").alias("cum_c"),
            pl.col("n").cum_sum().over("news_idx").alias("cum_n"),
        )
        .select("news_idx", "time", "cum_c", "cum_n")
        .sort("time")
        .collect()
    )
    queries = pl.DataFrame(
        {
            "news_idx": sd.cand,
            "time": np.repeat(sd.time, np.diff(sd.offsets)),
        }
    ).with_columns(
        pl.col("news_idx").cast(events["news_idx"].dtype),
        pl.col("time").cast(events["time"].dtype),
        (pl.col("time") - WINDOW).cast(events["time"].dtype).alias("start"),
        pl.int_range(pl.len()).alias("row"),
    )

    def cum_before(on: str) -> pl.DataFrame:
        q = queries.select("row", "news_idx", pl.col(on).alias("t")).sort("t")
        return (
            q.join_asof(
                events.rename({"time": "t"}),
                on="t",
                by="news_idx",
                strategy="backward",
                allow_exact_matches=False,
                check_sortedness=False,  # both sides are sorted by t above
            )
            .sort("row")
            .select(pl.col("cum_c").fill_null(0), pl.col("cum_n").fill_null(0))
        )

    end, start = cum_before("time"), cum_before("start")
    clicks = (end["cum_c"] - start["cum_c"]).to_numpy().astype(np.float64)
    shows = (end["cum_n"] - start["cum_n"]).to_numpy().astype(np.float64)
    return clicks, shows


def smoothed_ctr(
    clicks: NDArray[np.float64], shows: NDArray[np.float64], prior: float, kappa: float
) -> NDArray[np.float64]:
    return (clicks + kappa * prior) / (shows + kappa)


def run_o(ctx: EvalContext, kappa: float) -> BaselineRun:
    _, prior = train_click_counts(ctx)
    clicks, shows = windowed_counts(ctx)
    p = smoothed_ctr(clicks, shows, prior, kappa)
    return BaselineRun(
        scores=p,
        probs=p,
        info={"kappa": kappa, "prior_ctr": prior, "window_hours": 24},
    )
