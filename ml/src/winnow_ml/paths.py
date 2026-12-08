"""Repository paths. Data and model locations can be overridden with WINNOW_DATA_DIR / WINNOW_MODELS_DIR."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path


@cache
def repo_root() -> Path:
    """The Winnow repo root: the first parent whose pyproject.toml defines the uv workspace."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        manifest = parent / "pyproject.toml"
        if manifest.is_file() and "[tool.uv.workspace]" in manifest.read_text(encoding="utf-8"):
            return parent
    raise RuntimeError(f"Could not locate the Winnow repo root above {here}")


def data_dir() -> Path:
    return Path(os.environ.get("WINNOW_DATA_DIR", repo_root() / "data")).resolve()


def models_dir() -> Path:
    return Path(os.environ.get("WINNOW_MODELS_DIR", repo_root() / "models")).resolve()


def fixtures_dir() -> Path:
    return repo_root() / "tests" / "fixtures"
