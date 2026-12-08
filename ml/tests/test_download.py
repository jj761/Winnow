"""Downloader tests with an in-memory HTTP server (no network)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest

from winnow_ml.data import download as dl


def _zip_bytes(prefix: str = "") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{prefix}behaviors.tsv", "1\tU1\t11/9/2019 9:00:00 AM\t\tN1-1\n")
        zf.writestr(f"{prefix}news.tsv", "N1\tsports\tsoccer\tT\tA\turl\t[]\t[]\n")
        zf.writestr(f"{prefix}entity_embedding.vec", "unused")
        zf.writestr("../evil/behaviors.tsv.bak", "must not escape")
    return buf.getvalue()


PAYLOAD = _zip_bytes()


def _server(payload: bytes, calls: list[httpx.Request]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        rng = request.headers.get("Range")
        if rng:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            if start >= len(payload):
                return httpx.Response(416)
            body = payload[start:]
            return httpx.Response(206, content=body, headers={"Content-Length": str(len(body))})
        return httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_license_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WINNOW_DATA_DIR", str(tmp_path))
    with pytest.raises(dl.LicenseNotAccepted):
        dl.download_dataset(("MINDsmall_train",))
    (tmp_path / "LICENSE_ACCEPTED").touch()
    dl.require_license()  # no error once accepted


def test_download_records_then_verifies(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    sums = tmp_path / "sums.json"
    path = dl.fetch_zip(
        "X",
        base_url="https://h/r",
        zips_dir=tmp_path,
        checksum_path=sums,
        client=_server(PAYLOAD, calls),
    )
    assert path.read_bytes() == PAYLOAD
    assert str(calls[0].url) == "https://h/r/X.zip"
    rec = json.loads(sums.read_text())["X"]
    assert rec["size"] == len(PAYLOAD) and rec["source"] == "https://h/r/X.zip"

    # second run: file present -> verified, no network
    calls.clear()
    dl.fetch_zip("X", zips_dir=tmp_path, checksum_path=sums, client=_server(PAYLOAD, calls))
    assert calls == []

    # corruption is caught
    corrupted = bytearray(PAYLOAD)
    corrupted[len(corrupted) // 2] ^= 0xFF  # flip one byte
    path.write_bytes(bytes(corrupted))
    with pytest.raises(dl.ChecksumMismatch):
        dl.fetch_zip("X", zips_dir=tmp_path, checksum_path=sums)


def test_resume_from_partial(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    (tmp_path / "X.zip.part").write_bytes(PAYLOAD[:100])
    path = dl.fetch_zip(
        "X", zips_dir=tmp_path, checksum_path=tmp_path / "s.json", client=_server(PAYLOAD, calls)
    )
    assert calls[0].headers["Range"] == "bytes=100-"
    assert path.read_bytes() == PAYLOAD


def test_hf_token_only_sent_to_huggingface(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_value")
    calls: list[httpx.Request] = []
    dl.fetch_zip(
        "A",
        base_url="https://huggingface.co/datasets/x/y/resolve/main",
        zips_dir=tmp_path,
        checksum_path=tmp_path / "s.json",
        client=_server(PAYLOAD, calls),
    )
    assert calls[0].headers["Authorization"] == "Bearer hf_test_value"
    calls.clear()
    dl.fetch_zip(
        "B",
        base_url="https://elsewhere.example/r",
        zips_dir=tmp_path,
        checksum_path=tmp_path / "s.json",
        client=_server(PAYLOAD, calls),
    )
    assert "Authorization" not in calls[0].headers


def test_gated_dataset_gives_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dl, "hf_token", lambda: None)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(dl.AccessDenied, match="hf auth login"):
        dl.fetch_zip(
            "C",
            base_url="https://huggingface.co/datasets/x/y/resolve/main",
            zips_dir=tmp_path,
            checksum_path=tmp_path / "s.json",
            client=client,
        )


def test_manual_zip_is_recorded(tmp_path: Path) -> None:
    (tmp_path / "X.zip").write_bytes(PAYLOAD)
    sums = tmp_path / "s.json"
    dl.fetch_zip("X", zips_dir=tmp_path, checksum_path=sums)
    assert json.loads(sums.read_text())["X"]["source"] == "manual"


@pytest.mark.parametrize("prefix", ["", "MINDsmall_train/"])
def test_extract_only_wanted_files_safely(tmp_path: Path, prefix: str) -> None:
    z = tmp_path / "x.zip"
    z.write_bytes(_zip_bytes(prefix))
    out = tmp_path / "out"
    dl.extract(z, out)
    assert sorted(p.name for p in out.iterdir()) == ["behaviors.tsv", "news.tsv"]
    assert not (tmp_path / "evil").exists()
