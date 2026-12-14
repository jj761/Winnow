"""`winnow data validate`: integrity checks on prepared data; fails loudly.

Writes an aggregate-only report to ``results/metrics/validate_<dataset>.json`` (safe to
commit: it contains counts and shares, no rows).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from winnow_ml.data.datasets import DatasetSpec
from winnow_ml.paths import fixtures_dir, repo_root
from winnow_ml.util import write_json

# Expected impressions per raw file, from the MIND paper/site (±5% tolerance). For the
# synthetic fixture, exact values come from its manifest. Actual numbers go in DATA.md.
EXPECTED_IMPRESSIONS: dict[str, dict[str, int]] = {
    "mind-small": {"train": 156_965, "test": 73_152},
    "mind-large": {"train": 2_232_748, "test": 376_471},
}
TOLERANCE = 0.05
MAX_HISTORY_VARIANT_SHARE = 0.001


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class Report:
    dataset: str
    checks: list[Check] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append(Check(name, ok, detail))

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def _expected(spec: DatasetSpec) -> dict[str, int] | None:
    if spec.name == "mini":
        summary = json.loads((fixtures_dir() / "mini_mind" / "manifest.json").read_text())[
            "summary"
        ]
        return {"train": summary["train_impressions"], "test": summary["dev_impressions"]}
    return EXPECTED_IMPRESSIONS.get(spec.name)


def validate(spec: DatasetSpec, processed: Path | None = None) -> Report:
    d = processed or spec.processed_dir
    if not (d / "impressions.parquet").is_file():
        raise FileNotFoundError(f"{d} has no prepared data; run `winnow data prepare` first")
    rep = Report(spec.name)
    imps = pl.read_parquet(d / "impressions.parquet")
    hist = pl.read_parquet(d / "history.parquet")
    events = pl.scan_parquet(d / "events" / "*.parquet")

    # 1. row counts per raw file
    per_src = dict(imps.group_by("src").len().iter_rows())
    expected = _expected(spec)
    if expected is None:
        rep.add("row counts", False, f"no expected counts for {spec.name}")
    else:
        bad = {
            src: (per_src.get(src, 0), exp)
            for src, exp in expected.items()
            if abs(per_src.get(src, 0) - exp) > TOLERANCE * exp
        }
        rep.add("row counts", not bad, f"impressions per file {per_src}; expected {expected}")

    # 2. ids resolve
    unknown_cands = imps.select(
        pl.col("cand_idx").list.eval(pl.element().is_null()).list.sum().sum()
    ).item()
    unknown_hist = int(hist["n_unknown"].sum())
    rep.add(
        "ids exist in news",
        unknown_cands == 0 and unknown_hist == 0,
        f"unknown candidate ids={unknown_cands}, unknown history ids={unknown_hist}",
    )

    # 3. labels and candidate lists
    n_cands = imps["cand_idx"].list.len()
    bad_labels = imps.select(
        pl.col("label")
        .list.eval(pl.element().is_null() | ~pl.element().is_in([0, 1]))
        .list.sum()
        .sum()
    ).item()
    rep.add("labels in {0,1}", bad_labels == 0, f"bad labels={bad_labels}")
    rep.add(
        "≥1 candidate per impression",
        int((n_cands == 0).sum()) == 0,
        f"min candidates={n_cands.min()}",
    )
    rep.add(
        "label/candidate lengths match",
        bool((imps["label"].list.len() == n_cands).all()),
        "",
    )

    # 4. no duplicate impression ids within a raw file
    dups = (
        imps.group_by("src")
        .agg((pl.len() - pl.col("orig_imp_id").n_unique()).alias("d"))["d"]
        .sum()
    )
    rep.add("no duplicate impression_id", dups == 0, f"duplicates={dups}")

    # 5. time ordering train < val < test
    span = {
        r["split"]: (r["lo"], r["hi"])
        for r in imps.group_by("split")
        .agg(pl.col("time").min().alias("lo"), pl.col("time").max().alias("hi"))
        .to_dicts()
    }
    ordered = {"train", "val", "test"} <= span.keys() and (
        span["train"][1] < span["val"][0] and span["val"][1] < span["test"][0]
    )
    rep.add(
        "time order train < val < test",
        bool(ordered),
        str({k: (str(a), str(b)) for k, (a, b) in span.items()}),
    )

    # 6. history semantics: constant per user within a file?
    variant_share = float((hist["n_variants"] > 1).mean())  # type: ignore[arg-type]
    both = (
        hist.group_by("user_idx")
        .agg(pl.col("src").n_unique().alias("n_src"), pl.col("hist_idx").n_unique().alias("n_hist"))
        .filter(pl.col("n_src") == 2)
    )
    same_across = float((both["n_hist"] == 1).mean()) if both.height else float("nan")  # type: ignore[arg-type]
    rep.add(
        "history constant per user within a file",
        variant_share <= MAX_HISTORY_VARIANT_SHARE,
        f"share of (user,file) with >1 history variant = {variant_share:.4%}",
    )

    # ---- statistics (reported, not pass/fail)
    clicked = imps["label"].list.sum() > 0
    train_seen = (
        events.filter(pl.col("split") == "train")
        .select("news_idx")
        .unique()
        .collect()["news_idx"]
        .to_list()
    )
    hist_train = (
        hist.filter(pl.col("src") == "train")["hist_idx"].explode().drop_nulls().unique().to_list()
    )
    seen = pl.Series("seen", list(set(train_seen) | set(hist_train)), dtype=pl.Int32)

    def cold_share(split: str) -> float:
        ev = events.filter(pl.col("split") == split).select("news_idx").collect()["news_idx"]
        return float((~ev.is_in(seen.implode())).mean()) if len(ev) else float("nan")  # type: ignore[arg-type]

    rep.stats = {
        "impressions_by_split": dict(imps.group_by("split").len().iter_rows()),
        "share_impressions_with_click": round(float(clicked.mean()), 4),  # type: ignore[arg-type]
        "overall_ctr": round(float(imps["label"].explode().cast(pl.Float64).mean()), 4),  # type: ignore[arg-type]
        "cold_start_share_val": round(cold_share("val"), 4),
        "cold_start_share_test": round(cold_share("test"), 4),
        "history_variant_share": round(variant_share, 6),
        "users_in_both_files": both.height,
        "share_same_history_across_files": round(same_across, 4) if both.height else None,
        "empty_history_share": round(float((hist["hist_len"] == 0).mean()), 4),  # type: ignore[arg-type]
    }
    return rep


def write_report(rep: Report) -> Path:
    path = repo_root() / "results" / "metrics" / f"validate_{rep.dataset}.json"
    write_json(
        path,
        {
            "dataset": rep.dataset,
            "ok": rep.ok,
            "checks": [c.__dict__ for c in rep.checks],
            "stats": rep.stats,
        },
    )
    return path


def print_report(rep: Report) -> None:
    print(f"\nvalidate {rep.dataset}")
    for c in rep.checks:
        print(f"  {'PASS' if c.ok else 'FAIL'}  {c.name:<42} {c.detail}")
    print("  stats:")
    for k, v in rep.stats.items():
        print(f"    {k:<34} {v}")
    print(f"  RESULT: {'OK' if rep.ok else 'FAILED'}\n")
