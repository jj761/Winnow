"""The frozen text encoder, at the revision the model bundle names in ``text_encoder.json``.

It must match the offline embeddings exactly (``winnow_ml.data.embed``): same model, same
revision, CPU, L2-normalized output, stored as float16. A test compares the two.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Encoder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        """L2-normalized embeddings, shape (len(texts), dim)."""
        ...


class SentenceEncoder:
    def __init__(self, name: str, revision: str, dim: int, batch_size: int = 64) -> None:
        from sentence_transformers import SentenceTransformer

        self.name, self.revision, self.dim = name, revision, dim
        self.batch_size = batch_size
        self._model = SentenceTransformer(name, revision=revision, device="cpu")
        dim_of = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        got = dim_of()
        if got != dim:
            raise ValueError(f"{name}@{revision} gives {got}-dim embeddings, expected {dim}")

    @classmethod
    def for_bundle(cls, bundle_dir: Path) -> SentenceEncoder:
        """The encoder the bundle's models were trained on (its ``text_encoder.json``)."""
        spec = json.loads((bundle_dir / "text_encoder.json").read_text(encoding="utf-8"))
        if spec.get("revision") in (None, "", "none"):
            raise ValueError(f"{bundle_dir} has no pinned text encoder (a test fixture?)")
        return cls(str(spec["name"]), str(spec["revision"]), int(spec["dim"]))

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)
