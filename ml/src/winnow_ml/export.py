"""`winnow export`: the serving bundle ``models/<version>/``.

ONNX graphs (opset 17; batch and candidate axes are dynamic, the history axis is fixed at
``max_hist`` because tracing bakes the sequence length into the encoder's reshapes, so the
service pads every history to ``max_hist`` with mask 0):

* ``item_tower.onnx``: retrieval item tower, ``text (n, 384), cat (n,), sub (n,) -> vec (n, d)``;
* ``user_tower.onnx``: retrieval user tower, ``hist (b, L, d), mask (b, L) -> user (b, d)``;
* ``ranker_item_tower.onnx``: the ranker's own (fine-tuned) item tower, same signature;
* ``ranker.onnx``: ``hist (b, L, d), mask (b, L), cand (b, g, d), dense (b, g, D), cat (b, g),
  sub (b, g) -> logits (b, g), attention (b, g, L)``; the ranker's user tower runs inside.

``cat`` / ``sub`` are the classifier's predicted codes plus one (0 = unknown); ``mask`` is
float (1 = real item) because ONNX runtimes handle float inputs more uniformly than bool;
``hist`` is newest first. Item vectors do not depend on the user, so the service computes them
once per article with both item towers.

The user tower is exported through a branch-free wrapper: the training code skips rows with an
empty history (data-dependent control flow that tracing cannot capture); the wrapper runs every
row, giving empty rows one dummy unmasked position, and then selects the ``[COLD]`` vector for
them. Rows with history get identical results (rows never interact in the encoder).

Also written: ``calibration.json``, ``feature_spec.json`` (dense input order, normalization,
defaults), the category classifiers, ``text_encoder.json``, ``metrics.json`` and ``MODEL_CARD.md``.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from winnow_ml.models.ranker import FactoredTargetAttention, Ranker, TargetAttention
from winnow_ml.models.towers import ItemTower, UserTower

OPSET = 17


class ItemTowerExport(nn.Module):
    def __init__(self, tower: ItemTower) -> None:
        super().__init__()
        if tower.cfg.id_only:
            raise ValueError("an ID-only item tower cannot score live articles")
        self.tower = tower

    def forward(self, text: Tensor, cat: Tensor, sub: Tensor) -> Tensor:
        x = torch.cat([text, self.tower.cat(cat), self.tower.sub(sub)], dim=-1)
        return F.normalize(self.tower.mlp(x), dim=-1)


class UserTowerExport(nn.Module):
    def __init__(self, tower: UserTower) -> None:
        super().__init__()
        self.tower = tower

    def forward(self, hist: Tensor, mask: Tensor) -> Tensor:
        t = self.tower
        m = mask > 0.5
        has = m.any(dim=1)
        first = torch.zeros_like(m)
        first[:, 0] = True
        m_safe = m | (first & ~has[:, None])  # bool Where has no ONNX Runtime kernel
        if t.encoder is not None and t.pool is not None:
            pos = torch.arange(hist.shape[1], device=hist.device)
            x = t.encoder(hist + t.pos(pos)[None], src_key_padding_mask=~m_safe)
            pooled, _ = t.pool(x, m_safe)
        else:
            w = m_safe.to(hist.dtype)
            pooled = (hist * w[..., None]).sum(1) / w.sum(1, keepdim=True)
        out = torch.where(has[:, None], t.out(pooled), t.cold.expand(hist.shape[0], -1))
        return F.normalize(out, dim=-1)


class RankerExport(nn.Module):
    def __init__(self, ranker: Ranker) -> None:
        super().__init__()
        att = ranker.att
        if isinstance(att, TargetAttention):  # same function, cheaper graph
            ranker = copy.deepcopy(ranker)
            ranker.att = FactoredTargetAttention(att)
        self.ranker = ranker
        self.user = UserTowerExport(ranker.towers.user)

    def forward(
        self, hist: Tensor, mask: Tensor, cand: Tensor, dense: Tensor, cat: Tensor, sub: Tensor
    ) -> tuple[Tensor, Tensor]:
        m = mask > 0.5
        u = self.user(hist, mask)
        return self.ranker(u, hist, m, cand, dense, cat, sub)


def _export(model: nn.Module, args: tuple[Tensor, ...], path: Path, names: dict[str, Any]) -> None:
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        args,
        str(path),
        input_names=names["inputs"],
        output_names=names["outputs"],
        dynamic_axes=names["axes"],
        opset_version=OPSET,
        dynamo=False,
    )


def export_item_tower(tower: ItemTower, path: Path) -> None:
    n = 3
    args = (
        torch.randn(n, tower.cfg.text_dim),
        torch.zeros(n, dtype=torch.long),
        torch.zeros(n, dtype=torch.long),
    )
    _export(
        ItemTowerExport(tower),
        args,
        path,
        {
            "inputs": ["text", "cat", "sub"],
            "outputs": ["vec"],
            "axes": {"text": {0: "n"}, "cat": {0: "n"}, "sub": {0: "n"}, "vec": {0: "n"}},
        },
    )


def export_user_tower(tower: UserTower, path: Path) -> None:
    b, length, d = 2, tower.cfg.max_hist, tower.cfg.dim
    args = (torch.randn(b, length, d), torch.ones(b, length))
    _export(
        UserTowerExport(tower),
        args,
        path,
        {
            "inputs": ["hist", "mask"],
            "outputs": ["user"],
            "axes": {"hist": {0: "b"}, "mask": {0: "b"}, "user": {0: "b"}},
        },
    )


def export_ranker(ranker: Ranker, path: Path) -> None:
    b, g, length = 2, 3, ranker.towers.cfg.max_hist
    d, n_dense = ranker.towers.cfg.dim, ranker.cfg.n_dense
    args = (
        torch.randn(b, length, d),
        torch.ones(b, length),
        torch.randn(b, g, d),
        torch.randn(b, g, max(n_dense, 1))[..., :n_dense],
        torch.ones(b, g, dtype=torch.long),
        torch.ones(b, g, dtype=torch.long),
    )
    _export(
        RankerExport(ranker),
        args,
        path,
        {
            "inputs": ["hist", "mask", "cand", "dense", "cat", "sub"],
            "outputs": ["logits", "attention"],
            "axes": {
                "hist": {0: "b"},
                "mask": {0: "b"},
                "cand": {0: "b", 1: "g"},
                "dense": {0: "b", 1: "g"},
                "cat": {0: "b", 1: "g"},
                "sub": {0: "b", 1: "g"},
                "logits": {0: "b", 1: "g"},
                "attention": {0: "b", 1: "g"},
            },
        },
    )


def export_bundle(
    out: Path,
    two_tower_dir: Path,
    ranker_dir: Path,
    processed: Path,
    clf_dir: Path,
    encoder: dict[str, Any],
    metrics: dict[str, Any],
    model_card: Callable[[dict[str, Any]], str],
) -> dict[str, Any]:
    """Write the full serving bundle to ``out`` and return its manifest."""
    from winnow_ml.features.build import features_dir
    from winnow_ml.train.ranker import dense_names, load_ranker
    from winnow_ml.train.two_tower import load_model

    out.mkdir(parents=True, exist_ok=True)
    two_tower, _ = load_model(two_tower_dir)
    ranker, cal, ckpt = load_ranker(ranker_dir)
    export_item_tower(two_tower.item, out / "item_tower.onnx")
    export_user_tower(two_tower.user, out / "user_tower.onnx")
    export_item_tower(ranker.towers.item, out / "ranker_item_tower.onnx")
    export_ranker(ranker, out / "ranker.onnx")

    norm = json.loads((features_dir(processed) / "norm.json").read_text(encoding="utf-8"))
    spec = json.loads((features_dir(processed) / "feature_spec.json").read_text(encoding="utf-8"))
    (out / "calibration.json").write_text(json.dumps(cal.to_dict(), indent=2), encoding="utf-8")
    (out / "feature_spec.json").write_text(
        json.dumps(
            {"dense_inputs": dense_names(processed), "normalization": norm, "features": spec},
            indent=2,
        ),
        encoding="utf-8",
    )
    for name in ("category.joblib", "subcategory.joblib"):
        shutil.copyfile(clf_dir / name, out / name.replace(".joblib", "_clf.joblib"))
    (out / "text_encoder.json").write_text(json.dumps(encoder, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    manifest: dict[str, Any] = {
        "opset": OPSET,
        "two_tower": two_tower_dir.name,
        "ranker": ranker_dir.name,
        "setting": ckpt["train"]["setting"],
        "dim": two_tower.cfg.dim,
        "max_hist": two_tower.cfg.max_hist,
        "n_dense": ranker.cfg.n_dense,
        "files": sorted({p.name for p in out.iterdir()} | {"MODEL_CARD.md", "manifest.json"}),
    }
    (out / "MODEL_CARD.md").write_text(model_card(manifest), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def onnx_run(path: Path, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return [np.asarray(x) for x in sess.run(None, feeds)]
