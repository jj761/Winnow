"""`winnow check`: the Python half of the "keep it green" gate.

Runs, in order: ruff lint, ruff format check, pyright, pytest (everything except `slow`
and `integration`). It sets WINNOW_REQUIRE_REDIS=1 and WINNOW_REQUIRE_POSTGRES=1 so tests that need
Redis or Postgres FAIL when it is missing instead of silently skipping (see docs/DECISIONS.md).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass

from winnow_ml.paths import repo_root


@dataclass(frozen=True)
class Step:
    name: str
    args: list[str]


def _steps(include_types: bool) -> list[Step]:
    py = sys.executable
    steps = [
        Step("ruff lint", [py, "-m", "ruff", "check", "."]),
        Step("ruff format", [py, "-m", "ruff", "format", "--check", "."]),
    ]
    if include_types:
        steps.append(Step("pyright", [py, "-m", "pyright"]))
    steps.append(Step("pytest", [py, "-m", "pytest", "-q", "-m", "not slow and not integration"]))
    return steps


def run_check(include_types: bool = True) -> int:
    env = {
        **os.environ,
        "WINNOW_REQUIRE_REDIS": "1",
        "WINNOW_REQUIRE_POSTGRES": "1",
        "PYTHONUTF8": "1",
    }
    results: list[tuple[str, bool, float]] = []
    for step in _steps(include_types):
        print(f"\n=== {step.name} ===", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(step.args, cwd=repo_root(), env=env, check=False)
        results.append((step.name, proc.returncode == 0, time.perf_counter() - t0))
        if proc.returncode != 0:
            break  # fail fast: later steps are meaningless on a broken tree

    print("\n=== winnow check summary ===")
    for name, ok, secs in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<12} {secs:6.1f}s")
    all_ok = len(results) == len(_steps(include_types)) and all(ok for _, ok, _ in results)
    print("  RESULT:", "GREEN" if all_ok else "RED")
    return 0 if all_ok else 1
