"""The `winnow` command-line interface.

Command groups are added milestone by milestone. Only implemented
commands are registered, so `winnow --help` always shows what actually works.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

app = typer.Typer(
    name="winnow",
    help="Winnow: two-stage news recommender. Offline ML pipeline and project tooling.",
    no_args_is_help=True,
    add_completion=False,
)

data_app = typer.Typer(help="Data pipeline (MIND + synthetic fixtures).", no_args_is_help=True)
app.add_typer(data_app, name="data")
eval_app = typer.Typer(
    help="Offline evaluation (val; test only on a freeze tag).", no_args_is_help=True
)
app.add_typer(eval_app, name="eval")
train_app = typer.Typer(help="Model training.", no_args_is_help=True)
app.add_typer(train_app, name="train")
features_app = typer.Typer(help="Point-in-time feature tables.", no_args_is_help=True)
app.add_typer(features_app, name="features")
ann_app = typer.Typer(
    help="Approximate nearest-neighbour index (FAISS HNSW).", no_args_is_help=True
)
app.add_typer(ann_app, name="ann")


@app.command()
def check(
    no_types: Annotated[bool, typer.Option("--no-types", help="Skip pyright (faster).")] = False,
) -> None:
    """Lint, format check, type check and tests. Must be green before every commit."""
    from winnow_ml.check import run_check

    raise typer.Exit(run_check(include_types=not no_types))


@data_app.command("synth")
def data_synth(
    out: Annotated[
        Path | None,
        typer.Option(help="Output dir. Default: tests/fixtures/mini_mind"),
    ] = None,
    seed: Annotated[int, typer.Option(help="RNG seed (the committed fixtures use 0).")] = 0,
) -> None:
    """Generate the synthetic mini-MIND fixtures (MIND format, fake users/articles)."""
    from winnow_ml.data.synth import SynthConfig, write_mini_mind
    from winnow_ml.paths import fixtures_dir

    target = out or fixtures_dir() / "mini_mind"
    summary = write_mini_mind(target, SynthConfig(seed=seed))
    for key, value in summary.items():
        typer.echo(f"{key:>24}: {value}")
    typer.echo(f"wrote {target}")


DatasetOpt = Annotated[str, typer.Option("--dataset", "-d", help="mini | mind-small | mind-large")]


@data_app.command("download")
def data_download(
    dataset: DatasetOpt = "mind-small",
    base_url: Annotated[
        str | None, typer.Option(help="Override the download host (if MIND moved).")
    ] = None,
) -> None:
    """Download + verify + extract MIND (requires data/LICENSE_ACCEPTED)."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.download import (
        DEFAULT_BASE_URL,
        AccessDenied,
        LicenseNotAccepted,
        download_dataset,
    )

    spec = get_dataset(dataset)
    if not spec.zips:
        raise typer.BadParameter(f"{dataset} is not downloadable")
    try:
        download_dataset(spec.zips, base_url or DEFAULT_BASE_URL)
    except (LicenseNotAccepted, AccessDenied) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e


@data_app.command("prepare")
def data_prepare(dataset: DatasetOpt = "mini") -> None:
    """Parse MIND TSVs into typed parquet tables, splits and day pools."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.prepare import prepare

    prepare(get_dataset(dataset))


@data_app.command("validate")
def data_validate(dataset: DatasetOpt = "mini") -> None:
    """Integrity checks on prepared data. Exits non-zero on any failure."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.validate import print_report, validate, write_report

    rep = validate(get_dataset(dataset))
    print_report(rep)
    typer.echo(f"report: {write_report(rep)}")
    raise typer.Exit(0 if rep.ok else 1)


@data_app.command("eda")
def data_eda(dataset: DatasetOpt = "mini") -> None:
    """Descriptive tables and figures -> results/tables, results/figures."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.eda import run_eda

    typer.echo(f"wrote {run_eda(get_dataset(dataset))}")


@data_app.command("embed")
def data_embed(
    dataset: DatasetOpt = "mini",
    encoder: Annotated[
        str | None, typer.Option(help="Key in config/text_encoder.yaml (default: its `default`).")
    ] = None,
) -> None:
    """Embed every article with the pinned frozen text encoder (resumable)."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.embed import embed_dataset, get_encoder

    typer.echo(f"wrote {embed_dataset(get_dataset(dataset).processed_dir, get_encoder(encoder))}")


@data_app.command("encoder-bakeoff")
def data_encoder_bakeoff(dataset: DatasetOpt = "mini") -> None:
    """Embed with every candidate encoder; compare content-cosine metrics on VAL."""
    from winnow_ml.data.bakeoff import run_bakeoff
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.paths import repo_root
    from winnow_ml.util import write_json

    results = run_bakeoff(get_dataset(dataset).processed_dir)
    best = max(results, key=lambda k: results[k]["ndcg@10"])
    out = repo_root() / "results" / "metrics" / f"encoder_bakeoff_{dataset}.json"
    write_json(
        out,
        {"dataset": dataset, "split": "val", "metric": "ndcg@10", "best": best, "results": results},
    )
    typer.echo(f"best by val nDCG@10: {best}  (wrote {out})")


SplitOpt = Annotated[
    str, typer.Option("--split", "-s", help="val | test (test needs a freeze tag)")
]


@eval_app.command("baselines")
def eval_baselines(
    dataset: DatasetOpt = "mini",
    split: SplitOpt = "val",
    models: Annotated[
        str | None, typer.Option(help="Comma-separated subset, e.g. random,popularity-s")
    ] = None,
    seeds: Annotated[
        str | None, typer.Option(help="Comma-separated seeds (default: config)")
    ] = None,
    no_retrieval: Annotated[bool, typer.Option("--no-retrieval", help="Skip Recall@K.")] = False,
) -> None:
    """Random, popularity (S and O), content-cosine and BPR-MF on one split, with CIs."""
    from winnow_ml.eval.baselines import MODELS, run_baselines
    from winnow_ml.eval.guard import LockedSplitError

    try:
        run_baselines(
            dataset,
            split,
            models=tuple(models.split(",")) if models else MODELS,
            seeds=[int(x) for x in seeds.split(",")] if seeds else None,
            retrieval=not no_retrieval,
        )
    except LockedSplitError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e


@eval_app.command("rankers")
def eval_rankers(
    dataset: DatasetOpt = "mind-large",
    split: SplitOpt = "val",
    settings: Annotated[str, typer.Option(help="Comma-separated settings to evaluate.")] = "S,O",
) -> None:
    """Saved rankers (seeds 0-2 per setting) on one split, with intervals and paired
    differences against the baselines."""
    from winnow_ml.eval.ranker_eval import SEED_TAGS, evaluate_rankers

    wanted = {s.strip() for s in settings.split(",") if s.strip()}
    evaluate_rankers(dataset, split, {k: v for k, v in SEED_TAGS.items() if k in wanted})


@eval_app.command("rerank")
def eval_rerank(
    dataset: DatasetOpt = "mind-large",
    split: SplitOpt = "val",
    tags: Annotated[str, typer.Option(help="Comma-separated ranker runs.")] = "main,O",
    workers: Annotated[int, typer.Option(help="Worker processes.")] = 4,
) -> None:
    """Re-ranker lambda sweep (accuracy vs diversity) on one split, with the Pareto figure."""
    from winnow_ml.eval.rerank_eval import rerank_sweep

    for tag in [t.strip() for t in tags.split(",") if t.strip()]:
        res = rerank_sweep(dataset, split, tag, workers=workers)
        typer.echo(f"[rerank] {tag}: chosen lambda {res['chosen_lambda']:g}")


@eval_app.command("e2e")
def eval_e2e(
    dataset: DatasetOpt = "mind-large",
    split: SplitOpt = "val",
    tag: Annotated[str, typer.Option(help="Ranker run.")] = "O",
    lam: Annotated[
        float | None,
        typer.Option("--lambda", help="Re-ranker lambda (default: the one chosen on val)."),
    ] = None,
    workers: Annotated[int, typer.Option(help="Re-ranker worker processes.")] = 4,
) -> None:
    """Retrieval (top 500 of the day pool) -> ranker -> re-ranker: Hit@10 and Recall@10."""
    from winnow_ml.eval.e2e import evaluate_e2e

    evaluate_e2e(dataset, split, tag, lam, workers=workers)


@eval_app.command("cold-start")
def eval_cold_start(
    dataset: DatasetOpt = "mind-large",
    split: SplitOpt = "val",
    tag: Annotated[str, typer.Option(help="Setting-S ranker run.")] = "main",
) -> None:
    """nDCG@10 against history length (0/1/3/5/10/all) and simulated onboarding, for users
    first seen in the split."""
    from winnow_ml.eval.cold_start import evaluate_cold_start

    evaluate_cold_start(dataset, split, tag)


@eval_app.command("novelty")
def eval_novelty(
    dataset: DatasetOpt = "mind-large",
    tags: Annotated[str, typer.Option(help="Comma-separated two-tower runs.")] = "main",
) -> None:
    """Val day-pool Recall@100 split by new vs seen articles, for two-tower runs and
    content-cosine: overall, and with each group ranked only among its own articles."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.embed import load_embeddings
    from winnow_ml.models.baselines.base import EvalContext
    from winnow_ml.models.baselines.content_cosine import CosineItemScorer, UserVectors
    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.train.two_tower import (
        TowerScorer,
        load_model,
        pool_recall_by_novelty,
        recall_within_novelty,
        split_user_vectors,
    )
    from winnow_ml.util import write_json

    ds = get_dataset(dataset)
    emb = load_embeddings(ds.processed_dir)
    ctx = EvalContext(ds.processed_dir, "val", emb=emb)
    scorers: dict[str, Any] = {
        "content-cosine": CosineItemScorer(UserVectors(ctx.histories, emb, ctx.split.user_idx), emb)
    }
    for tag in tags.split(","):
        model, iv = load_model(models_dir() / "two_tower" / dataset / tag)
        users, uv = split_user_vectors(ds.processed_dir, model, iv, "val")
        scorers[f"two-tower/{tag}"] = TowerScorer(users, uv, iv)
    out: dict[str, Any] = {"dataset": dataset, "split": "val", "models": {}}
    for name, sc in scorers.items():
        r = pool_recall_by_novelty(ctx, sc)
        r.update(recall_within_novelty(ctx, sc))
        out["models"][name] = r
        typer.echo(
            f"{name:22s} " + "  ".join(f"{k} {v:.4f}" for k, v in r.items() if "recall" in k)
        )
    path = repo_root() / "results" / "metrics" / f"novelty_{dataset}.json"
    write_json(path, out)
    typer.echo(f"wrote {path}")


@train_app.command("category-clf")
def train_category_clf(
    dataset: DatasetOpt = "mini",
    encoder: Annotated[str | None, typer.Option(help="Text encoder (default: config)")] = None,
) -> None:
    """Category and subcategory classifiers with cross-fitted predictions for every article."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.embed import get_encoder, load_embeddings
    from winnow_ml.models.category_clf import train_category_clf as train
    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.util import write_json

    ds = get_dataset(dataset)
    enc = get_encoder(encoder)
    typer.echo(f"[category-clf] {dataset}, encoder {enc.key}")
    metrics = train(
        ds.processed_dir,
        load_embeddings(ds.processed_dir, enc.key),
        models_dir() / "category_clf" / dataset,
    )
    metrics["encoder"] = enc.key
    out = repo_root() / "results" / "metrics" / f"category_clf_{dataset}.json"
    write_json(out, metrics)
    typer.echo(f"wrote {out}")


@train_app.command("two-tower")
def train_two_tower(
    dataset: DatasetOpt = "mini",
    tag: Annotated[str, typer.Option(help="Run name (output folder and metrics file).")] = "main",
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override a setting of config/two_tower.yaml: key=value."),
    ] = None,
) -> None:
    """Two-tower retrieval model: train with early stopping on val, save weights, item vectors
    and metrics."""
    import time

    import yaml

    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.embed import load_embeddings
    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.train import two_tower as tt
    from winnow_ml.util import write_json

    ds = get_dataset(dataset)
    raw = yaml.safe_load((repo_root() / "config" / "two_tower.yaml").read_text(encoding="utf-8"))
    cfg = tt.with_overrides(tt.TrainConfig(**raw["defaults"]), tt.parse_overrides(set_ or []))
    typer.echo(f"[two-tower] {dataset}/{tag}: {cfg}")
    t0 = time.perf_counter()
    res = tt.train_two_tower(ds.processed_dir, load_embeddings(ds.processed_dir), cfg)
    tt.save_result(res, models_dir() / "two_tower" / dataset / tag)
    out = repo_root() / "results" / "metrics" / f"two_tower_{dataset}_{tag}.json"
    write_json(out, tt.result_json(res, dataset, tag, time.perf_counter() - t0))
    typer.echo(f"wrote {out}")


@train_app.command("ranker")
def train_ranker(
    dataset: DatasetOpt = "mini",
    tag: Annotated[str, typer.Option(help="Run name (output folder and metrics file).")] = "main",
    two_tower: Annotated[
        str | None,
        typer.Option(help="Two-tower run whose towers start the ranker (default: config)."),
    ] = None,
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override a setting of config/ranker.yaml: key=value."),
    ] = None,
) -> None:
    """Ranker: train on impression groups with early stopping on val nDCG@10, calibrate, save
    weights and metrics."""
    import time

    import yaml

    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.embed import load_embeddings
    from winnow_ml.eval.calibration import plot_reliability
    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.train import ranker as rk
    from winnow_ml.train.two_tower import parse_overrides
    from winnow_ml.util import write_json

    ds = get_dataset(dataset)
    raw = yaml.safe_load((repo_root() / "config" / "ranker.yaml").read_text(encoding="utf-8"))
    cfg = rk.with_overrides(
        rk.RankerTrainConfig(**raw["defaults"]),
        parse_overrides(set_ or [], rk.RankerTrainConfig),
    )
    tt_tag = two_tower or str(raw["two_tower"])
    tt_dir = models_dir() / "two_tower" / dataset / tt_tag
    if not (tt_dir / "model.pt").exists():
        raise typer.BadParameter(f"no two-tower model at {tt_dir}; train it first")
    typer.echo(f"[ranker] {dataset}/{tag} from two-tower {tt_tag}: {cfg}")
    t0 = time.perf_counter()
    res = rk.train_ranker(ds.processed_dir, load_embeddings(ds.processed_dir), tt_dir, cfg)
    rk.save_ranker(res, models_dir() / "ranker" / dataset / tag, tt_dir)
    root = repo_root() / "results"
    out = root / "metrics" / f"ranker_{dataset}_{tag}.json"
    write_json(out, rk.result_json(res, dataset, tag, tt_tag, time.perf_counter() - t0))
    labels = rk.load_split(ds.processed_dir, "val").label
    plot_reliability(
        res.calibrator(res.val_logits),
        labels,
        f"Ranker {dataset}/{tag}, val (calibrated, {res.calibrator.kind})",
        root / "figures" / f"calibration_{dataset}_val_ranker-{tag}.png",
    )
    typer.echo(f"wrote {out}")


@ann_app.command("bench")
def ann_bench(
    dataset: DatasetOpt = "mind-large",
    tag: Annotated[str, typer.Option(help="Two-tower run whose vectors to index.")] = "main",
) -> None:
    """Recall vs exact search, latency, build time and memory at three pool sizes."""
    from winnow_ml.ann.bench import N_QUERIES, plot_bench, run_bench
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.eval.data import load_pools
    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.train.two_tower import load_model, split_user_vectors
    from winnow_ml.util import write_json

    ds = get_dataset(dataset)
    model, item_vecs = load_model(models_dir() / "two_tower" / dataset / tag)
    _, queries = split_user_vectors(ds.processed_dir, model, item_vecs, "val", N_QUERIES)
    day, pool = next(iter(load_pools(ds.processed_dir, "val").items()))
    typer.echo(f"[ann] {dataset}/{tag}: {len(queries):,} val users as queries, day pool {day}")
    result = run_bench(item_vecs, queries, pool.astype(np.int64))
    result.update({"dataset": dataset, "tag": tag, "day": str(day)})
    out = repo_root() / "results" / "metrics" / f"ann_{dataset}.json"
    write_json(out, result)
    plot_bench(
        result,
        repo_root() / "results" / "figures" / f"ann_{dataset}.png",
        f"HNSW (M=32, efConstruction=200) on {dataset} two-tower vectors",
    )
    typer.echo(f"wrote {out}; chosen efSearch {result['chosen_ef_search']}")


@ann_app.command("build")
def ann_build(
    dataset: DatasetOpt = "mind-large",
    tag: Annotated[str, typer.Option(help="Two-tower run whose vectors to index.")] = "main",
) -> None:
    """HNSW index over every article vector, with the efSearch chosen by `winnow ann bench`."""
    import json

    import faiss  # pyright: ignore[reportMissingTypeStubs]

    from winnow_ml.ann.hnsw import build_hnsw, set_ef_search
    from winnow_ml.paths import models_dir, repo_root

    bench = repo_root() / "results" / "metrics" / f"ann_{dataset}.json"
    if not bench.exists():
        raise typer.BadParameter(f"run `winnow ann bench -d {dataset}` first ({bench} missing)")
    ef = int(json.loads(bench.read_text(encoding="utf-8"))["chosen_ef_search"])
    run = models_dir() / "two_tower" / dataset / tag
    vecs = np.load(run / "item_vectors.npy")
    built = build_hnsw(vecs[1:])
    set_ef_search(built.index, ef)
    faiss.write_index(built.index, str(run / "hnsw.faiss"))
    typer.echo(
        f"wrote {run / 'hnsw.faiss'}: {len(vecs) - 1:,} vectors, efSearch {ef}, "
        f"{built.build_seconds:.1f}s, row i = news_idx i + 1"
    )


@features_app.command("build")
def features_build(
    dataset: DatasetOpt = "mini",
    setting: Annotated[str, typer.Option("--setting", help="S | O")] = "S",
    rebuild_train: Annotated[
        bool, typer.Option("--rebuild-train", help="Rebuild train features too.")
    ] = False,
    skip_train: Annotated[
        bool,
        typer.Option(
            "--skip-train", help="Never write train features (to run beside the build that does)."
        ),
    ] = False,
) -> None:
    """Replay events in time order and write as-of feature tables for one setting."""
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.embed import load_embeddings
    from winnow_ml.features.build import build_features, summary
    from winnow_ml.paths import repo_root
    from winnow_ml.util import write_json

    ds = get_dataset(dataset)
    manifest = build_features(
        ds.processed_dir, setting, load_embeddings(ds.processed_dir), rebuild_train, skip_train
    )
    manifest["summary"] = {
        split: summary(ds.processed_dir, setting, split) for split in manifest["rows"]
    }
    out = repo_root() / "results" / "metrics" / f"features_{dataset}_{setting}.json"
    write_json(out, manifest)
    typer.echo(f"wrote {out}")


@app.command()
def report() -> None:
    """Regenerate docs/RESULTS.md from results/metrics/*.json."""
    from winnow_ml.report import write_results

    typer.echo(f"wrote {write_results()}")


serve_app = typer.Typer(help="Local serving helpers.", no_args_is_help=True)
app.add_typer(serve_app, name="serve")


@serve_app.command("seed")
def serve_seed(
    source: Annotated[str, typer.Option(help="fixture | mind-small | mind-large")] = "fixture",
    limit: Annotated[int, typer.Option(help="Articles to load.")] = 3000,
    hours: Annotated[float, typer.Option(help="Spread ingest times over this many hours.")] = 60.0,
    version: Annotated[str, typer.Option(help="Model bundle under models/.")] = "v1",
) -> None:
    """Load articles into the serving database (Postgres) and announce them to recsvc."""
    import os

    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.serving_seed import seed_articles

    db = os.environ.get("DATABASE_URL")
    if not db:
        raise typer.BadParameter("set DATABASE_URL (see .env.example)")
    bundle = (
        repo_root() / "tests" / "fixtures" / "serving" / "bundle"
        if version == "fixture"
        else models_dir() / version
    )
    ids = seed_articles(source, db, os.environ.get("REDIS_URL"), bundle, limit, hours)
    typer.echo(f"[seed] inserted {len(ids)} articles from {source}")


@serve_app.command("simulate")
def serve_simulate(
    users: Annotated[int, typer.Option(help="Simulated users.")] = 100,
    rounds: Annotated[int, typer.Option(help="Feeds per user.")] = 3,
    seed: Annotated[int, typer.Option(help="Random seed (also names the users).")] = 0,
    version: Annotated[str, typer.Option(help="Bundle whose category list to use.")] = "v1",
) -> None:
    """Simulated users read feeds from a running recsvc and send view and click events."""
    import os

    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.serving_sim import simulate

    bundle = (
        repo_root() / "tests" / "fixtures" / "serving" / "bundle"
        if version == "fixture"
        else models_dir() / version
    )
    import joblib

    cats = list(joblib.load(bundle / "category_clf.joblib")["classes"])
    out = simulate(
        os.environ.get("RECSVC_URL", "http://localhost:8000"),
        os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
        cats,
        users,
        rounds,
        seed,
    )
    typer.echo(f"[simulate] {out}")


@app.command("export-fixture")
def export_fixture_cmd() -> None:
    """Train a small bundle on the synthetic mini-MIND and write tests/fixtures/serving/ (the
    service tests run on it)."""
    from winnow_ml.fixture_bundle import build_fixture_bundle
    from winnow_ml.paths import repo_root

    info = build_fixture_bundle(repo_root() / "tests" / "fixtures" / "serving")
    typer.echo(f"[fixture] {info['articles']} articles, metrics {info['metrics']}")


@app.command("export")
def export_cmd(
    version: Annotated[str, typer.Option(help="Bundle name under models/.")] = "v1",
    dataset: DatasetOpt = "mind-large",
    ranker: Annotated[str, typer.Option(help="Ranker run to serve.")] = "O",
    split: Annotated[str, typer.Option(help="Split whose results go in the model card.")] = "test",
) -> None:
    """Write the serving bundle models/<version>/ (ONNX graphs, calibration, feature spec,
    classifiers, encoder, metrics, model card) and check every graph against PyTorch."""
    import numpy as np
    import torch
    import yaml

    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.eval.ranker_eval import ranker_dir
    from winnow_ml.export import export_bundle, onnx_run
    from winnow_ml.model_card import collect_metrics, model_card
    from winnow_ml.paths import models_dir, repo_root
    from winnow_ml.train.ranker import load_ranker

    processed = get_dataset(dataset).processed_dir
    _, _, ckpt = load_ranker(ranker_dir(dataset, ranker))
    tt_dir = models_dir() / "two_tower" / dataset / str(ckpt["two_tower"])
    enc_cfg = yaml.safe_load((repo_root() / "config" / "text_encoder.yaml").read_text("utf-8"))
    encoder = {"key": enc_cfg["default"], **enc_cfg["candidates"][enc_cfg["default"]]}
    metrics = collect_metrics(dataset, split, ranker)
    out = models_dir() / version
    manifest = export_bundle(
        out,
        tt_dir,
        ranker_dir(dataset, ranker),
        processed,
        models_dir() / "category_clf" / dataset,
        encoder,
        metrics,
        lambda man: model_card(metrics, man, encoder),
    )
    # Parity on the real weights: random inputs shaped like serving's.
    from winnow_ml.train.two_tower import load_model

    tt, _ = load_model(tt_dir)
    rk, _, _ = load_ranker(ranker_dir(dataset, ranker))
    rng = np.random.default_rng(0)
    n, length, g = 1000, tt.cfg.max_hist, 20
    text = rng.normal(size=(n, tt.cfg.text_dim)).astype(np.float32) / 20
    cat = rng.integers(0, tt.cfg.n_cat + 1, n).astype(np.int64)
    sub = rng.integers(0, tt.cfg.n_sub + 1, n).astype(np.int64)
    worst = 0.0
    with torch.no_grad():
        for name, tower in (("item_tower", tt.item), ("ranker_item_tower", rk.towers.item)):
            want = tower(
                torch.from_numpy(text), torch.from_numpy(cat), torch.from_numpy(sub), torch.zeros(n)
            ).numpy()
            (got,) = onnx_run(out / f"{name}.onnx", {"text": text, "cat": cat, "sub": sub})
            worst = max(worst, float(np.abs(got - want).max()))
        vecs = tt.item(
            torch.from_numpy(text), torch.from_numpy(cat), torch.from_numpy(sub), torch.zeros(n)
        ).numpy()
        b = n // g
        lens = rng.integers(0, length + 1, b)
        mask = (np.arange(length)[None] < lens[:, None]).astype(np.float32)
        hist = vecs[rng.integers(0, n, (b, length))] * mask[..., None]
        want_u = tt.user(torch.from_numpy(hist), torch.from_numpy(mask > 0.5)).numpy()
        (got_u,) = onnx_run(out / "user_tower.onnx", {"hist": hist, "mask": mask})
        worst = max(worst, float(np.abs(got_u - want_u).max()))
        cand = vecs[rng.integers(0, n, (b, g))]
        dense = rng.normal(size=(b, g, rk.cfg.n_dense)).astype(np.float32)
        cc = rng.integers(0, tt.cfg.n_cat + 1, (b, g)).astype(np.int64)
        cs = rng.integers(0, tt.cfg.n_sub + 1, (b, g)).astype(np.int64)
        h, mk = torch.from_numpy(hist), torch.from_numpy(mask > 0.5)
        want_l, want_a = rk(
            rk.towers.user(h, mk),
            h,
            mk,
            torch.from_numpy(cand),
            torch.from_numpy(dense),
            torch.from_numpy(cc),
            torch.from_numpy(cs),
        )
        got_l, got_a = onnx_run(
            out / "ranker.onnx",
            {"hist": hist, "mask": mask, "cand": cand, "dense": dense, "cat": cc, "sub": cs},
        )
        worst = max(
            worst,
            float(np.abs(got_l - want_l.numpy()).max()),
            float(np.abs(got_a - want_a.numpy()).max()),
        )
    typer.echo(f"[export] {out}: {len(manifest['files'])} files; max |ONNX - PyTorch| {worst:.2e}")
    if worst > 1e-4:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
