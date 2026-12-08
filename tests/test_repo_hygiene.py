"""Repo-wide guards: the old project name never comes back, and no MIND data is committed."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_NAME = "s" + "ift"  # spelled in pieces so this file doesn't trip its own check
NAME_ALLOWLIST: set[str] = set()
BINARY_SUFFIXES = {".png", ".onnx", ".npy", ".parquet", ".joblib", ".zip", ".ico", ".woff2"}


def _repo_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [p for p in out.splitlines() if p and (ROOT / p).is_file()]


def test_old_project_name_is_gone() -> None:
    offenders: list[str] = []
    for rel in _repo_files():
        if rel in NAME_ALLOWLIST:
            continue
        if OLD_NAME in rel.lower():
            offenders.append(f"{rel} (path)")
            continue
        if Path(rel).suffix.lower() in BINARY_SUFFIXES:
            continue
        text = (ROOT / rel).read_bytes().decode("utf-8", errors="ignore").lower()
        if OLD_NAME in text:
            offenders.append(rel)
    assert not offenders, f"old project name found in: {offenders}"


def test_no_mind_data_outside_fixtures() -> None:
    """MIND is licensed for non-commercial research and must never be redistributed."""
    mind_names = {"behaviors.tsv", "news.tsv", "entity_embedding.vec", "relation_embedding.vec"}
    bad = [
        rel
        for rel in _repo_files()
        if Path(rel).name in mind_names and not rel.startswith("tests/fixtures/mini_mind/")
    ]
    bad += [rel for rel in _repo_files() if rel.startswith(("data/", "models/"))]
    assert not bad, f"MIND-like data files outside the synthetic fixtures: {bad}"
