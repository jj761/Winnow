"""The committed OpenAPI document is recsvc's contract with the product API. If this fails, run
``pnpm gen:types``, which rewrites the document and the TypeScript types generated from it."""

from __future__ import annotations

from winnow_recsvc.openapi import COMMITTED, render, schema


def test_committed_openapi_matches_the_app() -> None:
    assert COMMITTED.read_text(encoding="utf-8") == render(), "stale: run `pnpm gen:types`"


def test_every_route_the_api_calls_has_a_typed_response() -> None:
    paths = schema()["paths"]
    for path, method in (
        ("/recommend", "post"),
        ("/onboard", "post"),
        ("/explain/{request_id}/{article_id}", "get"),
        ("/health", "get"),
    ):
        ok = paths[path][method]["responses"]["200"]["content"]["application/json"]["schema"]
        assert "$ref" in ok, f"{method.upper()} {path} has no response model"
