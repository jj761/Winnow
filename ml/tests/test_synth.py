"""Tests for the synthetic mini-MIND fixtures (generator + committed output)."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from winnow_ml.data.synth import SynthConfig, write_mini_mind
from winnow_ml.paths import fixtures_dir

FIXTURE = fixtures_dir() / "mini_mind"


def _read_behaviors(path: Path) -> list[list[str]]:
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]


def _read_news(path: Path) -> dict[str, list[str]]:
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    return {r[0]: r for r in rows}


def test_committed_fixture_matches_generator(tmp_path: Path) -> None:
    """The committed files are exactly what the generator produces (seed 0)."""
    write_mini_mind(tmp_path, SynthConfig(seed=0))
    fresh = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    committed = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
    assert fresh == committed, "fixtures are stale: run `uv run winnow data synth`"
    for rel, digest in committed["sha256"].items():
        import hashlib

        assert hashlib.sha256((FIXTURE / rel).read_bytes()).hexdigest() == digest, rel


def test_generator_is_deterministic(tmp_path: Path) -> None:
    a = write_mini_mind(tmp_path / "a", SynthConfig(seed=7))
    b = write_mini_mind(tmp_path / "b", SynthConfig(seed=7))
    assert a == b
    assert (tmp_path / "a/train/behaviors.tsv").read_bytes() == (
        tmp_path / "b/train/behaviors.tsv"
    ).read_bytes()


@pytest.mark.parametrize("split", ["train", "dev"])
def test_mind_format(split: str) -> None:
    behaviors = _read_behaviors(FIXTURE / split / "behaviors.tsv")
    news = _read_news(FIXTURE / split / "news.tsv")
    assert all(len(r) == 8 for r in news.values())
    ids = [r[0] for r in behaviors]
    assert len(ids) == len(set(ids)), "duplicate impression ids"
    assert ids[0] == "1", "impression ids start at 1, as in MIND"
    for imp_id, uid, t, hist, imps in behaviors:
        assert uid.startswith("U") and imp_id.isdigit()
        datetime.strptime(t, "%m/%d/%Y %I:%M:%S %p")
        for h in hist.split():
            assert h in news
        pairs = [p.rsplit("-", 1) for p in imps.split()]
        assert pairs, "every impression has candidates"
        assert all(nid in news and lab in {"0", "1"} for nid, lab in pairs)
        assert any(lab == "1" for _, lab in pairs), "every impression has a click"


def test_realistic_structure() -> None:
    summary = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))["summary"]
    assert summary["dev_new_candidate_share"] > 0.2, "need item cold start in dev"
    train = _read_behaviors(FIXTURE / "train" / "behaviors.tsv")
    assert any(r[3] == "" for r in train), "need users with empty history"
    dev_users = {r[1] for r in _read_behaviors(FIXTURE / "dev" / "behaviors.tsv")}
    assert dev_users - {r[1] for r in train}, "need brand-new users in dev"


def test_planted_preferences_are_learnable() -> None:
    """A trivial category-affinity scorer must beat random AUC by > 0.1 on dev.

    Stand-in until real models exist (M4/M5 add the real tiny-model tests). It proves the
    fixture carries signal a model can find.
    """
    train_news = _read_news(FIXTURE / "train" / "news.tsv")
    dev_news = _read_news(FIXTURE / "dev" / "news.tsv")
    cat = {k: v[1] for k, v in {**train_news, **dev_news}.items()}
    aucs: list[float] = []
    for _, _, _, hist, imps in _read_behaviors(FIXTURE / "dev" / "behaviors.tsv"):
        pairs = [p.rsplit("-", 1) for p in imps.split()]
        labels = np.array([int(lab) for _, lab in pairs])
        if labels.min() == labels.max():
            continue
        counts = Counter(cat[h] for h in hist.split())
        total = max(1, sum(counts.values()))
        scores = np.array([counts[cat[nid]] / total for nid, _ in pairs])
        aucs.append(float(roc_auc_score(labels, scores + 1e-9 * np.arange(len(scores)))))
    assert len(aucs) > 50
    assert float(np.mean(aucs)) > 0.6, (
        f"category-affinity AUC {np.mean(aucs):.3f} is too close to random"
    )
