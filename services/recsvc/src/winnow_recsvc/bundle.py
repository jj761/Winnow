"""A model bundle (``models/<version>/``) loaded for serving: ONNX sessions plus the files that
say how to feed them.

Category codes: the classifiers' ``classes`` order gives each category its code (0-based, -1 =
unknown); that is what the feature state stores. The ONNX graphs take ``code + 1`` (0 =
unknown/padding), as in training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from winnow_core.features.model_inputs import calibrate


def _session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


@dataclass
class Bundle:
    version: str
    path: Path
    manifest: dict[str, Any]
    dense_names: list[str]
    norm: dict[str, dict[str, Any]]
    calibration: dict[str, Any]
    categories: list[str]
    subcategories: list[str]
    item_tower: ort.InferenceSession
    user_tower: ort.InferenceSession
    ranker_item_tower: ort.InferenceSession
    ranker: ort.InferenceSession
    cat_clf: Any
    sub_clf: Any

    @property
    def dim(self) -> int:
        return int(self.manifest["dim"])

    @property
    def max_hist(self) -> int:
        return int(self.manifest["max_hist"])

    @classmethod
    def load(cls, path: Path, version: str | None = None, threads: int = 2) -> Bundle:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        spec = json.loads((path / "feature_spec.json").read_text(encoding="utf-8"))
        cal = json.loads((path / "calibration.json").read_text(encoding="utf-8"))
        cat = joblib.load(path / "category_clf.joblib")
        sub = joblib.load(path / "subcategory_clf.joblib")
        return cls(
            version=version or path.name,
            path=path,
            manifest=manifest,
            dense_names=list(spec["dense_inputs"]),
            norm=spec["normalization"],
            calibration=cal,
            categories=list(cat["classes"]),
            subcategories=list(sub["classes"]),
            item_tower=_session(path / "item_tower.onnx", threads),
            user_tower=_session(path / "user_tower.onnx", threads),
            ranker_item_tower=_session(path / "ranker_item_tower.onnx", threads),
            ranker=_session(path / "ranker.onnx", threads),
            cat_clf=cat["model"],
            sub_clf=sub["model"],
        )

    # ------------------------------------------------------------------ articles
    def classify(
        self, text_emb: NDArray[np.floating]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        """Predicted category code, subcategory code and category confidence per article."""
        x = np.asarray(text_emb, dtype=np.float32)
        pc = np.asarray(self.cat_clf.predict_proba(x))
        ps = np.asarray(self.sub_clf.predict_proba(x))
        cat_cols = np.array([self.categories.index(c) for c in self.cat_clf.classes_.tolist()])
        sub_cols = np.array([self.subcategories.index(c) for c in self.sub_clf.classes_.tolist()])
        return (
            cat_cols[pc.argmax(1)].astype(np.int64),
            sub_cols[ps.argmax(1)].astype(np.int64),
            pc.max(1).astype(np.float64),
        )

    def item_vectors(
        self, text_emb: NDArray[np.floating], cat: NDArray[np.integer], sub: NDArray[np.integer]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """(retrieval vectors, ranker vectors), each (n, dim) float32 unit length."""
        if len(text_emb) == 0:
            empty = np.zeros((0, self.dim), dtype=np.float32)
            return empty, empty
        feeds = {
            "text": np.asarray(text_emb, dtype=np.float32),
            "cat": np.asarray(cat, dtype=np.int64) + 1,
            "sub": np.asarray(sub, dtype=np.int64) + 1,
        }
        tt = np.asarray(self.item_tower.run(None, feeds)[0], dtype=np.float32)
        rk = np.asarray(self.ranker_item_tower.run(None, feeds)[0], dtype=np.float32)
        return tt, rk

    # ------------------------------------------------------------------ users and ranking
    def history_input(
        self, vecs: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Pad newest-first history vectors (n <= max_hist, dim) to the graphs' fixed length."""
        hist = np.zeros((1, self.max_hist, self.dim), dtype=np.float32)
        mask = np.zeros((1, self.max_hist), dtype=np.float32)
        n = min(len(vecs), self.max_hist)
        hist[0, :n] = vecs[:n]
        mask[0, :n] = 1.0
        return hist, mask

    def user_vector(
        self, hist: NDArray[np.float32], mask: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        out = self.user_tower.run(None, {"hist": hist, "mask": mask})[0]
        return np.asarray(out, dtype=np.float32)[0]

    def rank(
        self,
        hist: NDArray[np.float32],
        mask: NDArray[np.float32],
        cand: NDArray[np.float32],
        dense: NDArray[np.float32],
        cat: NDArray[np.integer],
        sub: NDArray[np.integer],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Logits (g,) and attention weights over the history (g, max_hist) for g candidates."""
        logits, att = self.ranker.run(
            None,
            {
                "hist": hist,
                "mask": mask,
                "cand": cand[None].astype(np.float32),
                "dense": dense[None].astype(np.float32),
                "cat": (np.asarray(cat, dtype=np.int64) + 1)[None],
                "sub": (np.asarray(sub, dtype=np.int64) + 1)[None],
            },
        )
        return np.asarray(logits, dtype=np.float32)[0], np.asarray(att, dtype=np.float32)[0]

    def p_click(self, logits: NDArray[np.floating]) -> NDArray[np.float64]:
        return calibrate(logits, self.calibration)
