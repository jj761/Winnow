"""Tests for `winnow data prepare` and `winnow data validate` on synthetic data."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from winnow_ml.data import prepare as prep
from winnow_ml.data.datasets import DatasetSpec, get_dataset
from winnow_ml.data.validate import validate

FIX = get_dataset("mini")


@pytest.fixture(scope="module")
def mini(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("prep") / "mini"
    mp = pytest.MonkeyPatch()
    mp.setattr(prep, "EVENTS_CHUNK_IMPRESSIONS", 500)  # force several event parts
    try:
        prep.prepare(FIX, out)
    finally:
        mp.undo()
    return out


def _raw_rows(path: Path) -> list[list[str]]:
    return [r.split("\t") for r in path.read_text(encoding="utf-8").splitlines()]


def test_tables_exist(mini: Path) -> None:
    for name in ("news", "users", "impressions", "history", "pools"):
        assert (mini / f"{name}.parquet").is_file()
    assert len(list((mini / "events").glob("part-*.parquet"))) > 1


def test_round_trip_matches_raw_tsv(mini: Path) -> None:
    news = pl.read_parquet(mini / "news.parquet")
    users = pl.read_parquet(mini / "users.parquet")
    id_of = dict(zip(news["news_idx"], news["news_id"], strict=True))
    uid_of = dict(zip(users["user_idx"], users["user_id"], strict=True))
    imps = pl.read_parquet(mini / "impressions.parquet")
    raw = {(r[0], "test"): r for r in _raw_rows(FIX.test_dir / "behaviors.tsv")}
    for row in imps.filter(pl.col("src") == "test").head(50).iter_rows(named=True):
        r = raw[(str(row["orig_imp_id"]), "test")]
        assert uid_of[row["user_idx"]] == r[1]
        assert row["time"] == datetime.strptime(r[2], "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=UTC)
        pairs = [p.rsplit("-", 1) for p in r[4].split()]
        assert [id_of[i] for i in row["cand_idx"]] == [p[0] for p in pairs]
        assert row["label"] == [int(p[1]) for p in pairs]


def test_dense_ids(mini: Path) -> None:
    news = pl.read_parquet(mini / "news.parquet")
    assert news["news_idx"].to_list() == list(range(1, news.height + 1)), "1-based, 0 = padding"
    assert news["news_id"].is_unique().all()


def test_history(mini: Path) -> None:
    hist = pl.read_parquet(mini / "history.parquet")
    assert (hist["hist_idx"].list.len() <= prep.HISTORY_CAP).all()
    assert (hist["hist_len"] == 0).any(), "empty histories must survive parsing"
    assert (hist["hist_len"] >= hist["hist_idx"].list.len()).all()


def test_events_ordered_and_complete(mini: Path) -> None:
    ev = pl.scan_parquet(mini / "events" / "*.parquet").collect()
    imps = pl.read_parquet(mini / "impressions.parquet")
    assert ev.height == int(imps["cand_idx"].list.len().sum())
    assert ev.select((pl.col("time").diff() >= pl.duration(seconds=0)).all()).item(0, 0) in (
        True,
        None,
    )
    assert ev["imp_id"].is_sorted()
    assert set(ev["split"].unique()) == {"train", "val", "test"}


def test_first_seen_is_earliest_impression(mini: Path) -> None:
    news = pl.read_parquet(mini / "news.parquet")
    ev = pl.scan_parquet(mini / "events" / "*.parquet").collect()
    expected = ev.group_by("news_idx").agg(pl.col("time").min())
    joined = expected.join(news, on="news_idx")
    assert (joined["time"] == joined["first_seen"]).all()


def test_pools_cover_impressions(mini: Path) -> None:
    pools = pl.read_parquet(mini / "pools.parquet")
    ev = pl.scan_parquet(mini / "events" / "*.parquet").collect()
    for split, date, pool in pools.iter_rows():
        shown = set(
            ev.filter((pl.col("split") == split) & (pl.col("time").dt.date() == date))["news_idx"]
        )
        assert shown == set(pool)


def test_validate_passes(mini: Path) -> None:
    rep = validate(FIX, mini)
    assert rep.ok, [c for c in rep.checks if not c.ok]
    assert 0 < float(rep.stats["cold_start_share_test"]) < 1  # type: ignore[arg-type]


# ---------------------------------------------------------------- corrupted inputs
def _write(d: Path, behaviors: list[str], news: list[str]) -> None:
    d.mkdir(parents=True)
    (d / "behaviors.tsv").write_text("\n".join(behaviors) + "\n", encoding="utf-8")
    (d / "news.tsv").write_text("\n".join(news) + "\n", encoding="utf-8")


NEWS = [f"N{i}\tsports\tsoccer\tTitle {i}\tAbstract {i}\turl\t[]\t[]" for i in range(1, 6)]


def _bad_dataset(tmp: Path, train: list[str], test: list[str]) -> DatasetSpec:
    _write(tmp / "train", train, NEWS)
    _write(tmp / "test", test, NEWS)
    return DatasetSpec("corrupt", tmp / "train", tmp / "test", ())


def _failed(spec: DatasetSpec, tmp: Path) -> set[str]:
    prep.prepare(spec, tmp / "out")
    return {c.name for c in validate(spec, tmp / "out").checks if not c.ok}


def test_validate_catches_unknown_ids_and_duplicates(tmp_path: Path) -> None:
    spec = _bad_dataset(
        tmp_path,
        [
            "1\tU1\t11/9/2019 9:00:00 AM\tN1 N99\tN2-1 N3-0",
            "1\tU2\t11/10/2019 9:00:00 AM\t\tN2-0 N3-1",  # duplicate id
        ],
        ["1\tU1\t11/11/2019 9:00:00 AM\tN1\tN4-1 N77-0"],
    )
    failed = _failed(spec, tmp_path)
    assert {"ids exist in news", "no duplicate impression_id"} <= failed


def test_validate_catches_time_order(tmp_path: Path) -> None:
    spec = _bad_dataset(
        tmp_path,
        ["1\tU1\t11/9/2019 9:00:00 AM\t\tN2-1 N3-0", "2\tU1\t11/12/2019 9:00:00 AM\t\tN2-1"],
        ["1\tU1\t11/10/2019 9:00:00 AM\t\tN4-1 N5-0"],  # test before val
    )
    assert "time order train < val < test" in _failed(spec, tmp_path)
