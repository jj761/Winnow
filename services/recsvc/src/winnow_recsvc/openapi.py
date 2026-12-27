"""recsvc's OpenAPI document, the contract the product API is written against.

``python -m winnow_recsvc.openapi <path>`` writes it (``pnpm gen:types`` then turns it into
TypeScript types). A test fails when the committed copy no longer matches the app.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

from winnow_recsvc.app import Service, create_app

COMMITTED = (
    Path(__file__).resolve().parents[4] / "packages" / "ts" / "shared" / "recsvc.openapi.json"
)


def schema() -> dict[str, Any]:
    """The schema of the routes; no model or service is loaded (the handlers never run)."""
    return create_app(cast(Service, None), start=False).openapi()


def render() -> str:
    return json.dumps(schema(), indent=2, sort_keys=True) + "\n"


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else COMMITTED
    out.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
