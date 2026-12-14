"""Encoder bake-off: content-cosine metrics on val for each candidate encoder, overall and
split into seen / new candidates. The winner by nDCG@10 becomes ``default`` in
config/text_encoder.yaml (recorded in DECISIONS.md). Validation split only: the test split is
never used for choices.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from winnow_ml.data.embed import emb_path, embed_dataset, encoder_config, get_encoder
from winnow_ml.models.baselines import content_cosine


def run_bakeoff(processed: Path) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for key in encoder_config()["candidates"]:  # type: ignore[union-attr]
        enc = get_encoder(str(key))
        path = emb_path(processed, enc.key)
        if not path.exists():
            print(f"[bakeoff] embedding with {enc.key} ({enc.name})", flush=True)
            embed_dataset(processed, enc)
        emb = np.load(path, mmap_mode="r")
        results[enc.key] = content_cosine.evaluate(processed, "val", emb, slices=True)
        print(
            f"[bakeoff] {enc.key}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in results[enc.key].items()),
            flush=True,
        )
    return results
