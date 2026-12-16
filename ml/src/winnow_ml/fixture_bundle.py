"""A small serving bundle trained on the synthetic mini-MIND, for the service tests.

The services load the same files as a real ``models/vN`` bundle; only the data is synthetic.
Text embeddings are not produced by a real encoder: each article gets its category's fixed
random direction plus noise, in the encoder's 384 dimensions, so the bundle has the real input
shapes and still carries a learnable signal (users in mini-MIND favour a few categories).

``winnow export fixture`` writes, under ``tests/fixtures/serving/``:

* ``bundle/``: the ONNX models, calibration, feature spec, classifiers and manifest;
* ``articles.parquet``: id, title, abstract, predicted category and subcategory names;
* ``text_emb.npy``: their float16 embeddings (row i = ``articles.parquet`` row i).
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

TEXT_DIM = 384
FIXTURE_ENCODER: dict[str, Any] = {
    "key": "fixture",
    "name": "synthetic category directions (tests only)",
    "revision": "none",
    "dim": TEXT_DIM,
    "license": "n/a",
}


def topic_embeddings(news: pl.DataFrame, seed: int = 0) -> NDArray[np.float16]:
    """Unit-length (max news_idx + 1, 384) embeddings: category direction + noise. Row 0 (the
    padding row) stays zero."""
    rng = np.random.default_rng(seed)
    cats = sorted(news["category"].unique().to_list())
    directions = rng.normal(size=(len(cats), TEXT_DIM))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    n = int(news["news_idx"].max()) + 1  # type: ignore[arg-type]
    emb = np.zeros((n, TEXT_DIM))
    for idx, cat in news.select("news_idx", "category").iter_rows():
        emb[idx] = directions[cats.index(cat)] + rng.normal(0, 0.6 / np.sqrt(TEXT_DIM), TEXT_DIM)
    emb[1:] /= np.linalg.norm(emb[1:], axis=1, keepdims=True)
    return emb.astype(np.float16)


def build_fixture_bundle(out: Path, log: bool = True) -> dict[str, Any]:
    from winnow_ml.data.datasets import get_dataset
    from winnow_ml.data.prepare import prepare
    from winnow_ml.export import export_bundle
    from winnow_ml.features.build import build_features
    from winnow_ml.models import category_clf
    from winnow_ml.train import ranker as rk
    from winnow_ml.train import two_tower as tt

    say = print if log else (lambda *_a, **_k: None)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        processed = work / "mini"
        prepare(get_dataset("mini"), processed)
        news = pl.read_parquet(processed / "news.parquet")
        emb = topic_embeddings(news)
        clf_dir = work / "clf"
        category_clf.train_category_clf(processed, emb, clf_dir, log=False)
        build_features(processed, "O", emb)
        say("[fixture] features built")
        tt_res = tt.train_two_tower(
            processed,
            emb,
            tt.TrainConfig(batch=128, epochs=3, patience=3, seed=0, threads=1),
            full_eval=False,
            log=False,
        )
        tt_dir = work / "two_tower"
        tt.save_result(tt_res, tt_dir)
        rk_res = rk.train_ranker(
            processed,
            emb,
            tt_dir,
            rk.RankerTrainConfig(setting="O", batch=128, epochs=3, patience=3, seed=0, threads=1),
            log=False,
        )
        rk_dir = work / "ranker"
        rk.save_ranker(rk_res, rk_dir, tt_dir)
        auc = float(rk_res.val["ranking"]["auc"])
        say(f"[fixture] ranker val AUC {auc:.3f}")

        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        metrics = {"dataset": "mini (synthetic)", "val_auc": round(auc, 4)}
        manifest = export_bundle(
            out / "bundle",
            tt_dir,
            rk_dir,
            processed,
            clf_dir,
            FIXTURE_ENCODER,
            metrics,
            lambda _m: "# Fixture bundle\n\nTrained on synthetic data, for tests only.\n",
        )

        cat, sub, vocab = category_clf.load_pred_codes(processed)
        ids = news["news_idx"].to_numpy()
        articles = pl.DataFrame(
            {
                "news_idx": ids,
                "title": news["title"],
                "abstract": news["abstract"],
                "category": [vocab["category"][c] for c in cat[ids].tolist()],
                "subcategory": [vocab["subcategory"][s] for s in sub[ids].tolist()],
                "true_category": news["category"],
            }
        )
        articles.write_parquet(out / "articles.parquet")
        np.save(out / "text_emb.npy", emb[ids])
        (out / "README.md").write_text(
            "Synthetic serving fixture written by `winnow export fixture`; see "
            "`winnow_ml.fixture_bundle`. Do not edit by hand.\n",
            encoding="utf-8",
        )
        info = {"manifest": manifest, "metrics": metrics, "articles": len(articles)}
        (out / "fixture.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        return info
