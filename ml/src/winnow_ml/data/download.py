"""`winnow data download`: fetch MIND zips, verify them, extract the two files we use.


* **License gate.** Refuses to run unless ``data/LICENSE_ACCEPTED`` exists (see docs/SETUP.md).
* **Resumable.** Streams to ``<name>.zip.part`` and resumes with an HTTP Range request.
* **Integrity.** On first download the size and SHA-256 go into ``docs/data_checksums.json``
  (committed; hashes only, no data). Later runs verify against it and fail on mismatch.
* **Manual fallback.** A zip already in ``data/raw/zips/`` is verified (or
  recorded, if new) and used without any network access. ``--base-url`` overrides the host.
* **Extraction.** Only ``behaviors.tsv`` and ``news.tsv`` are extracted (by basename, which
  also rules out zip path traversal) into ``data/raw/<name>/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import httpx

from winnow_ml.paths import data_dir, repo_root

# The original Azure blob (mind201910small.blob.core.windows.net/release) now answers
# 409 "Public access is not permitted". As of 2026-12-08 the official page
# https://msnews.github.io/ links these Hugging Face URLs for the same zips.
DEFAULT_BASE_URL = "https://huggingface.co/datasets/yjw1029/MIND/resolve/main"
HF_HOSTS = {"huggingface.co"}
WANTED_FILES = ("behaviors.tsv", "news.tsv")
USER_AGENT = "winnow-research-downloader/0.1"
CHUNK = 1 << 20


class LicenseNotAccepted(RuntimeError):
    pass


class ChecksumMismatch(RuntimeError):
    pass


def license_file() -> Path:
    return data_dir() / "LICENSE_ACCEPTED"


def default_checksum_path() -> Path:
    return repo_root() / "docs" / "data_checksums.json"


def require_license() -> None:
    if not license_file().is_file():
        raise LicenseNotAccepted(
            f"{license_file()} not found. Read the MIND license (docs/SETUP.md, step 2) "
            "and create that empty file to accept it. Downloading is refused until then."
        )


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def _load_checksums(path: Path) -> dict[str, dict[str, object]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _save_checksums(path: Path, data: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


class AccessDenied(RuntimeError):
    pass


def hf_token() -> str | None:
    """The user's own Hugging Face token: HF_TOKEN, else the one saved by `hf auth login`.

    Never logged or printed. It is only sent to huggingface.co; httpx drops the
    Authorization header when a redirect leaves that host (e.g. to the file CDN).
    """
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def _auth_headers(url: str) -> dict[str, str]:
    if httpx.URL(url).host in HF_HOSTS:
        token = hf_token()
        if token:
            return {"Authorization": f"Bearer {token}"}
    return {}


def _stream(client: httpx.Client, url: str, part: Path) -> None:
    """Download url into `part`, resuming from its current size if the server allows."""
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT, **_auth_headers(url)}
    if have:
        headers["Range"] = f"bytes={have}-"
    with client.stream("GET", url, headers=headers) as resp:
        if resp.status_code == 416:  # range not satisfiable: already complete
            return
        if resp.status_code in (401, 403) and httpx.URL(url).host in HF_HOSTS:
            raise AccessDenied(
                f"Hugging Face refused {url} ({resp.status_code}). The MIND files are gated: "
                "sign in at https://huggingface.co, accept the terms on "
                "https://huggingface.co/datasets/yjw1029/MIND, then run `uv run hf auth login` "
                "(docs/SETUP.md, step 3)."
            )
        resp.raise_for_status()
        resumed = resp.status_code == 206
        mode = "ab" if resumed else "wb"
        total = int(resp.headers.get("Content-Length", 0)) + (have if resumed else 0)
        done = have if resumed else 0
        next_report = 0.0
        with part.open(mode) as f:
            for block in resp.iter_bytes(CHUNK):
                f.write(block)
                done += len(block)
                if total and done / total >= next_report:
                    print(f"    {done / 1e6:8.1f} / {total / 1e6:.1f} MB", flush=True)
                    next_report += 0.1


def fetch_zip(
    name: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    zips_dir: Path | None = None,
    checksum_path: Path | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Return a verified local path to `<name>.zip`, downloading it if needed."""
    zips = zips_dir or data_dir() / "raw" / "zips"
    zips.mkdir(parents=True, exist_ok=True)
    target = zips / f"{name}.zip"
    sums_path = checksum_path or default_checksum_path()
    sums = _load_checksums(sums_path)
    url = f"{base_url.rstrip('/')}/{name}.zip"
    source = "manual"

    if not target.is_file():
        part = target.with_suffix(".zip.part")
        print(f"  downloading {url}", flush=True)
        own = client is None
        c = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=20.0))
        try:
            _stream(c, url, part)
        finally:
            if own:
                c.close()
        part.replace(target)
        source = url

    digest, size = sha256_of(target), target.stat().st_size
    known = sums.get(name)
    if known is None:
        sums[name] = {
            "sha256": digest,
            "size": size,
            "source": source,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        _save_checksums(sums_path, sums)
        print(f"  recorded checksum for {name}: {digest[:16]}… ({size:,} bytes)", flush=True)
    elif known["sha256"] != digest or known["size"] != size:
        raise ChecksumMismatch(
            f"{target} does not match docs/data_checksums.json "
            f"(expected {known['sha256']}, {known['size']} bytes; got {digest}, {size}). "
            "Delete the file and download again."
        )
    else:
        print(f"  verified {name} ({size:,} bytes)", flush=True)
    return target


def extract(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract only WANTED_FILES, by basename, into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        members = {Path(m.filename).name: m for m in zf.infolist() if not m.is_dir()}
        missing = [w for w in WANTED_FILES if w not in members]
        if missing:
            raise FileNotFoundError(f"{zip_path} lacks {missing}")
        for wanted in WANTED_FILES:
            dest = out_dir / wanted
            with zf.open(members[wanted]) as src, dest.open("wb") as dst:
                while block := src.read(CHUNK):
                    dst.write(block)
            written.append(dest)
    return written


def download_dataset(zip_names: tuple[str, ...], base_url: str = DEFAULT_BASE_URL) -> None:
    require_license()
    for name in zip_names:
        print(f"[download] {name}", flush=True)
        path = fetch_zip(name, base_url=base_url)
        extract(path, data_dir() / "raw" / name)
        print(f"  extracted to data/raw/{name}/", flush=True)
