# Setup

One-time steps before running the pipeline. Everything else is scripted.

## 1. Docker Desktop
Postgres and Redis run in Docker (later, the whole app does too).

1. Install **Docker Desktop** from https://www.docker.com/products/docker-desktop/. On Windows, keep **"Use WSL 2 instead of Hyper-V"** ticked.
2. Start Docker Desktop and wait until it reports *Engine running*. Terminals opened before the install won't see `docker`; open a new one.
3. From the repo root:
   ```powershell
   docker compose up -d
   ```
   ```powershell
   pnpm run doctor
   ```
   `pnpm run doctor` should print **ALL GOOD**, and `docker compose ps` should show `postgres` and `redis` as *healthy*.

## 2. Accept the MIND license
MIND is free for **non-commercial research** under the Microsoft Research License: research use only, no redistribution of the data, cite the MIND paper.

1. Read the license linked from https://msnews.github.io/.
2. If you agree, create the empty file `data/LICENSE_ACCEPTED`:
   ```powershell
   New-Item -ItemType Directory -Force data | Out-Null; New-Item -ItemType File data\LICENSE_ACCEPTED
   ```
   `winnow data download` refuses to run without it. The four zips total about 1–1.5 GB.

## 3. Get access to the MIND files on Hugging Face
The original Azure host now refuses public access (HTTP 409). The official page links the zips at `huggingface.co/datasets/yjw1029/MIND`, which is **gated**: sign in and accept its terms once (approval is automatic).

1. Sign in at https://huggingface.co (a free account is enough).
2. Open https://huggingface.co/datasets/yjw1029/MIND and accept the access conditions.
3. Create a **read** token at https://huggingface.co/settings/tokens.
4. From the repo root:
   ```powershell
   uv run hf auth login
   ```
   The token is stored locally, and `winnow data download` sends it only to huggingface.co. Setting `HF_TOKEN` in the environment works too.

**Without a token:** download `MINDsmall_train.zip`, `MINDsmall_dev.zip`, `MINDlarge_train.zip` and `MINDlarge_dev.zip` in a browser and put them in `data/raw/zips/`. The downloader verifies and uses them as they are, with no network access. The same works if the host moves again; `--base-url` also overrides it.
