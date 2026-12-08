"""The test-split lock.

Everything is tuned on val. The test split may only be evaluated on a commit tagged
``offline-freeze-<n>`` (EVAL_PROTOCOL.md): tag, then run every reported configuration on test
once. Any later change needs a new tag and a full re-run.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

from winnow_ml.paths import repo_root

FREEZE_PREFIX = "offline-freeze-"


class LockedSplitError(RuntimeError):
    pass


def head_tags() -> list[str]:
    """Tags pointing at HEAD of the Winnow repo."""
    out = subprocess.run(
        ["git", "tag", "--points-at", "HEAD"],
        cwd=repo_root(),
        capture_output=True,
        text=True,
        check=True,
    )
    return [t.strip() for t in out.stdout.splitlines() if t.strip()]


def require_unlocked(split: str, tags: Sequence[str] | None = None) -> None:
    """Raise unless ``split`` may be evaluated: val/train always; test only on a freeze tag."""
    if split != "test":
        return
    found = list(tags) if tags is not None else head_tags()
    if not any(t.startswith(FREEZE_PREFIX) for t in found):
        raise LockedSplitError(
            "The test split is locked: HEAD has no offline-freeze-* tag. Tune on val, then "
            "tag the commit (git tag offline-freeze-N) and evaluate every reported "
            "configuration on test once."
        )
