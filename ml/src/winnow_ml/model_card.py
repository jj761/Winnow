"""MODEL_CARD.md and metrics.json of an exported bundle, built from the results files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from winnow_ml.paths import repo_root


def _load(name: str) -> dict[str, Any] | None:
    p = repo_root() / "results" / "metrics" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _ci(d: dict[str, float]) -> str:
    return f"{d['mean']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]"


def collect_metrics(dataset: str, split: str, ranker: str) -> dict[str, Any]:
    out: dict[str, Any] = {"dataset": dataset, "split": split}
    w = _load(f"winnow_{dataset}_{split}.json")
    if w:
        out["rankers"] = {
            s: {
                "tags": v["tags"],
                "ci95": v["ci95"],
                "diff_vs": v["diff_vs"],
                "ece": v["summary"].get("calibration/ece"),
            }
            for s, v in w["settings"].items()
        }
        out["best_setting_s_baseline"] = w.get("best_setting_s_baseline")
    e = _load(f"e2e_{dataset}_{split}_{ranker}.json")
    if e:
        out["e2e"] = {k: e[k] for k in ("k", "lambda", "stages") if k in e}
        out["e2e"]["retrieval_recall"] = e.get(f"retrieval/recall@{e.get('k', 500)}")
    r = _load(f"rerank_{dataset}_val_{ranker}.json")
    if r:
        out["rerank"] = {"chosen_lambda": r["chosen_lambda"], "chosen_on": "val"}
    c = _load(f"cold_start_{dataset}_{split}.json")
    if c:
        out["cold_start"] = {
            "population": c["population"],
            "ndcg@10": {
                m: {lvl: v["ndcg@10"] for lvl, v in by.items()} for m, by in c["results"].items()
            },
        }
    return out


def model_card(m: dict[str, Any], manifest: dict[str, Any], encoder: dict[str, Any]) -> str:
    lines = [
        "# Winnow model card",
        "",
        "## What it is",
        "A two-stage news recommender: a two-tower retrieval model picks a few hundred articles "
        "from the day's pool, a ranker (target attention over the reading history, a DCN-v2 "
        "cross network and as-of features) orders them, and a re-ranker removes near-duplicates, "
        "caps each category at 3 per 10 and mixes topics (MMR).",
        "",
        f"- Ranker served: `{manifest['ranker']}` (setting {manifest['setting']}: features "
        f"updated as events arrive). Retrieval: two-tower `{manifest['two_tower']}`.",
        f"- Text encoder: `{encoder.get('name')}` at revision `{encoder.get('revision')}` "
        f"({encoder.get('dim')} dimensions), frozen.",
        f"- Vectors: {manifest['dim']} dimensions; histories padded to {manifest['max_hist']} "
        "items, newest first.",
        "",
        "## Data",
        "Microsoft MIND-large (MSN News, US, October-November 2019), used under its research "
        "licence. Train is the training file minus its last day, validation is that last day, "
        "and test is the official dev file (later in time). All tuning used validation; test was "
        "run once per configuration after the `offline-freeze-1` tag.",
        "",
        "## Intended use",
        "Ordering a personal feed of news articles for consenting users of the Winnow demo. Not "
        "for any decision about people.",
        "",
        f"## Results ({m['dataset']} {m['split']})",
    ]
    rankers = m.get("rankers", {})
    if rankers:
        lines += [
            "",
            "Means over 3 seeds; 95% intervals from a cluster bootstrap over users (2,000 "
            "resamples). Differences are paired, per impression.",
            "",
            "| Ranker | nDCG@10 | AUC | MRR | ECE | Difference in nDCG@10 |",
            "|---|---|---|---|---|---|",
        ]
        for setting, v in rankers.items():
            diffs = "; ".join(f"vs {ref}: {_ci(d['ndcg@10'])}" for ref, d in v["diff_vs"].items())
            ece = v.get("ece") or {}
            lines.append(
                f"| setting {setting} | {_ci(v['ci95']['ndcg@10'])} | {_ci(v['ci95']['auc'])} | "
                f"{_ci(v['ci95']['mrr'])} | {ece.get('mean', float('nan')):.4f} | {diffs} |"
            )
    e = m.get("e2e")
    if e:
        st = e["stages"]
        lines += [
            "",
            f"Whole pipeline (top {e['k']} retrieved from the day pool, ranked, re-ranked with "
            f"λ = {e['lambda']:g}): retrieval keeps {e['retrieval_recall']:.1%} of clicks; "
            f"Recall@10 {st['retrieval']['recall@10']:.4f} (retrieval order) → "
            f"{st['ranker']['recall@10']:.4f} (ranker) → {st['reranked']['recall@10']:.4f} "
            f"(re-ranked); Hit@10 {st['reranked']['hit@10']:.4f}.",
        ]
    c = m.get("cold_start")
    if c:
        nd = c["ndcg@10"]
        w = nd.get("winnow", {})
        lines += [
            "",
            "## Cold start",
            f"Users first seen in the {m['split']} split ({c['population']['users']:,}): "
            "nDCG@10 with the history cut to its newest 0 / 1 / 3 / 5 / 10 clicks / all: "
            + " / ".join(f"{w.get(k, float('nan')):.3f}" for k in ("0", "1", "3", "5", "10", "all"))
            + f". With a simulated onboarding pick of topics: {w.get('onboarding', float('nan')):.3f}.",
            "New articles are handled by the text-based item tower (no article IDs are used).",
        ]
    lines += [
        "",
        "## Limitations",
        "- Trained on US news from 2019; the live audience, outlets and topics differ. There is "
        "no live experiment, so how much of the offline gain carries over to live readers is "
        "not measured.",
        "- The ranker's target attention adds little (about 0.005 nDCG@10) and its weights stay "
        "close to uniform on live articles, so they are not used to explain recommendations; "
        '"Why this?" cites the history items closest in text instead.',
        "- No position-bias modelling: MIND shuffles impressions, so there is no position signal "
        "to learn from, and live logs are not used for training.",
        "- Categories are predicted by a text classifier (about 75% accurate on MIND categories), "
        "so category features and the category cap inherit its mistakes.",
        "- Offline, the category cap and duplicate removal cost some nDCG@10 because MIND "
        "impressions reward same-topic clicks; they are kept for the reader, not the metric.",
        "- English only.",
        "",
        "## Files",
        *[f"- `{f}`" for f in manifest["files"]],
        "",
    ]
    return "\n".join(lines)


def write_card_inputs(out: Path, metrics: dict[str, Any]) -> None:
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
