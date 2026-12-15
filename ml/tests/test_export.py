"""ONNX exports compute the same functions as the PyTorch models (within 1e-4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from winnow_ml.export import (
    UserTowerExport,
    export_item_tower,
    export_ranker,
    export_user_tower,
    onnx_run,
)
from winnow_ml.models.ranker import Ranker, RankerConfig
from winnow_ml.models.towers import TowerConfig, TwoTower

TOL = 1e-4
N = 1000


@pytest.fixture(autouse=True)
def _one_thread() -> None:
    torch.set_num_threads(1)


def towers(pooling: str = "transformer") -> TwoTower:
    torch.manual_seed(0)
    m = TwoTower(TowerConfig(n_cat=5, n_sub=7, pooling=pooling))
    m.eval()
    return m


def ranker(attention: bool = True, dcn: bool = True) -> Ranker:
    torch.manual_seed(1)
    cfg = RankerConfig(n_dense=6, n_cat=5, n_sub=7, attention=attention, dcn=dcn)
    m = Ranker(cfg, TowerConfig(n_cat=5, n_sub=7))
    m.eval()
    return m


def random_histories(b: int, length: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit-vector histories with a random length per row, newest first; some rows empty."""
    rng = np.random.default_rng(seed)
    hist = rng.normal(size=(b, length, d)).astype(np.float32)
    hist /= np.linalg.norm(hist, axis=-1, keepdims=True)
    lens = rng.integers(0, length + 1, size=b)
    lens[:3] = [0, 1, length]  # always cover the edges
    mask = (np.arange(length)[None, :] < lens[:, None]).astype(np.float32)
    hist *= mask[..., None]  # padding positions hold zero vectors, as in serving
    return hist, mask


def test_item_tower_matches(tmp_path: Path) -> None:
    m = towers()
    path = tmp_path / "item.onnx"
    export_item_tower(m.item, path)
    rng = np.random.default_rng(0)
    text = rng.normal(size=(N, 384)).astype(np.float32)
    cat = rng.integers(0, 6, N).astype(np.int64)
    sub = rng.integers(0, 8, N).astype(np.int64)
    (got,) = onnx_run(path, {"text": text, "cat": cat, "sub": sub})
    with torch.no_grad():
        want = m.item(
            torch.from_numpy(text), torch.from_numpy(cat), torch.from_numpy(sub), torch.zeros(N)
        ).numpy()
    np.testing.assert_allclose(got, want, atol=TOL)


@pytest.mark.parametrize("pooling", ["transformer", "mean"])
def test_user_tower_matches_including_cold_rows(tmp_path: Path, pooling: str) -> None:
    m = towers(pooling)
    path = tmp_path / "user.onnx"
    export_user_tower(m.user, path)
    for b, seed in ((N, 0), (7, 1)):  # dynamic batch; histories padded to max_hist
        hist, mask = random_histories(b, 50, 128, seed)
        (got,) = onnx_run(path, {"hist": hist, "mask": mask})
        with torch.no_grad():
            want = m.user(torch.from_numpy(hist), torch.from_numpy(mask > 0.5)).numpy()
        np.testing.assert_allclose(got, want, atol=TOL)
        cold = mask.sum(1) == 0
        assert cold.any()
        np.testing.assert_allclose(got[cold], got[cold][:1].repeat(cold.sum(), 0), atol=TOL)


def test_user_wrapper_equals_training_tower() -> None:
    m = towers()
    hist, mask = random_histories(64, 12, 128, 3)
    with torch.no_grad():
        a = UserTowerExport(m.user)(torch.from_numpy(hist), torch.from_numpy(mask)).numpy()
        b = m.user(torch.from_numpy(hist), torch.from_numpy(mask > 0.5)).numpy()
    np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("variant", [{}, {"attention": False}, {"dcn": False}])
def test_ranker_matches_with_attention_weights(tmp_path: Path, variant: dict[str, bool]) -> None:
    m = ranker(**variant)
    path = tmp_path / "ranker.onnx"
    export_ranker(m, path)
    rng = np.random.default_rng(0)
    length = 50  # histories are padded to max_hist
    for b, g in ((200, 5), (31, 17)):  # dynamic batch and candidate count
        hist, mask = random_histories(b, length, 128, int(b))
        cand = rng.normal(size=(b, g, 128)).astype(np.float32)
        cand /= np.linalg.norm(cand, axis=-1, keepdims=True)
        dense = rng.normal(size=(b, g, 6)).astype(np.float32)
        cat = rng.integers(0, 6, (b, g)).astype(np.int64)
        sub = rng.integers(0, 8, (b, g)).astype(np.int64)
        got_logits, got_att = onnx_run(
            path,
            {"hist": hist, "mask": mask, "cand": cand, "dense": dense, "cat": cat, "sub": sub},
        )
        with torch.no_grad():
            h, mk = torch.from_numpy(hist), torch.from_numpy(mask > 0.5)
            u = m.towers.user(h, mk)
            want_logits, want_att = m(
                u,
                h,
                mk,
                torch.from_numpy(cand),
                torch.from_numpy(dense),
                torch.from_numpy(cat),
                torch.from_numpy(sub),
            )
        np.testing.assert_allclose(got_logits, want_logits.numpy(), atol=TOL)
        assert got_att.shape == (b, g, length)
        np.testing.assert_allclose(got_att, want_att.numpy(), atol=TOL)
