"""Dataset registry: where each dataset's raw files live and where processed output goes.

Each dataset has two raw MIND-format directories:
  * the *train file* -> split into ``train`` (all days but the last) and ``val`` (last day);
  * the *test file*  -> ``test`` (MIND ``dev`` is our held-out test).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from winnow_ml.paths import data_dir, fixtures_dir


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    train_dir: Path
    test_dir: Path
    zips: tuple[str, ...]  # official zip names (empty for the synthetic fixture)

    @property
    def processed_dir(self) -> Path:
        return data_dir() / "processed" / self.name


def _raw(name: str) -> Path:
    return data_dir() / "raw" / name


def get_dataset(name: str) -> DatasetSpec:
    if name == "mini":
        root = fixtures_dir() / "mini_mind"
        return DatasetSpec("mini", root / "train", root / "dev", ())
    if name == "mind-small":
        return DatasetSpec(
            "mind-small",
            _raw("MINDsmall_train"),
            _raw("MINDsmall_dev"),
            ("MINDsmall_train", "MINDsmall_dev"),
        )
    if name == "mind-large":
        return DatasetSpec(
            "mind-large",
            _raw("MINDlarge_train"),
            _raw("MINDlarge_dev"),
            ("MINDlarge_train", "MINDlarge_dev"),
        )
    raise ValueError(f"unknown dataset {name!r}; expected mini, mind-small or mind-large")


DATASET_NAMES = ("mini", "mind-small", "mind-large")
