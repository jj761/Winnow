# Winnow

A two-stage news recommender: two-tower retrieval with approximate nearest-neighbour search, a deep ranker, and a re-ranker for diversity and exploration. The models are trained and evaluated offline on Microsoft's [MIND](https://msnews.github.io/) dataset, then served live with real-time features.

> **Status:** nearly complete. The data pipeline, evaluation metrics and text embeddings are done; the models, serving stack, product API and web app are built; the remaining work is end-to-end tests and the write-up (see `docs/DECISIONS.md`).

## Features

Working now:
- **MIND data pipeline.** Resumable, checksum-verified download; a streaming Polars parser that turns the raw TSVs into typed Parquet tables (articles, users, impressions, histories, per-day candidate pools, a chunked event log) with train/val/test splits by time.
- **Validation.** `winnow data validate` checks id integrity, labels, duplicates, time order and history semantics, and compares row counts with the published MIND numbers.
- **EDA.** Tables and figures for category mix, CTR, history lengths, candidate counts, popularity and hourly traffic.
- **Ranking metrics.** AUC, MRR and nDCG@5/10 following the MIND definitions, property-tested against reference implementations.
- **Text embeddings.** Pinned sentence encoders (MiniLM-L6-v2, bge-small-en-v1.5), resumable sharded encoding, and an encoder bake-off using a content-cosine baseline on the validation split.
- **Synthetic fixtures.** A seeded mini-MIND generator with planted user preferences, so every test runs without the real dataset.

Planned:
- Two-tower retrieval with logQ-corrected sampled softmax and an HNSW index.
- A DIN + DCN-v2 ranker with temperature calibration.
- A re-ranker with near-duplicate removal, MMR diversity, category caps and Thompson-sampling exploration.
- A FastAPI model server with Redis real-time features, a live RSS ingestion worker, and an Express + React app.
- An interleaving experiment against a non-personalised baseline.

## Architecture

```
          offline (ml/, winnow CLI)                       online (services/, apps/)
MIND ─► prepare ─► features ─► two-tower ─► HNSW ┐
                           └─► ranker ─► calibrate├─► recsvc (FastAPI) ◄── api (Express) ◄── web (React)
                                                  │        ▲
RSS feeds ─► ingest ─► embed + classify ──────────┘   Redis features ◄── featurizer ◄── click events
```

`packages/py/winnow_core` holds the code shared by the offline and online paths (text normalization now; features and re-ranking later), so training and serving compute the same thing.

| Path | What |
|---|---|
| `packages/py/winnow_core` | Shared Python core |
| `ml/` | Offline ML (`winnow_ml`) and the `winnow` CLI |
| `services/` | `recsvc` (model server), `ingest`, `featurizer` |
| `apps/api`, `apps/web` | Product API (Express 5) and web app (React 19, Vite) |
| `packages/ts/shared` | Shared TypeScript contracts (zod) |
| `config/` | Pinned text encoders |
| `tests/fixtures/mini_mind` | Synthetic MIND-format fixtures (no real MIND data) |
| `results/` | Aggregate metrics, tables and figures |
| `docs/` | Setup, data notes, decisions, explainers |

## Getting started

Prerequisites: Git, [uv](https://docs.astral.sh/uv/), Node 22+, pnpm, and Docker Desktop. Python 3.12 is installed by uv.

```bash
uv sync                 # Python workspace (CPU-only torch)
pnpm install            # TypeScript workspace
docker compose up -d    # Postgres 16 + Redis 7
pnpm run doctor         # checks every prerequisite and prints a PASS/FAIL table
```

Run the checks (lint, format, types, tests):

```bash
uv run winnow check
pnpm check
```

`winnow check` expects Postgres and Redis from `docker compose` to be running. If another stack holds ports 5432 / 6379, point the tests at Winnow's with `PG_TEST_URL` (a database whose name ends in `_test`) and `REDIS_TEST_URL`.

The integration test runs the whole online system in its own compose project (`docker-compose.test.yml`, throwaway storage) against a generated feed, and needs the exported model bundle in `models/`:

```bash
uv run pytest -m integration tests/integration -v
```

## Usage

Everything runs on the synthetic fixture first:

```bash
uv run winnow data prepare -d mini
uv run winnow data validate -d mini
uv run winnow data eda -d mini
```

To use real MIND, follow [docs/SETUP.md](docs/SETUP.md) (accept the license, get Hugging Face access), then:

```bash
uv run winnow data download -d mind-small     # or mind-large
uv run winnow data prepare  -d mind-small
uv run winnow data validate -d mind-small     # writes results/metrics/validate_mind-small.json
uv run winnow data eda      -d mind-small     # writes results/tables and results/figures
uv run winnow data embed    -d mind-small     # text_emb.<encoder>.npy in data/processed/
uv run winnow data encoder-bakeoff -d mind-small
```

Raw and processed data live under `data/` and models under `models/`. Both are git-ignored; set `WINNOW_DATA_DIR` or `WINNOW_MODELS_DIR` to put them elsewhere. Run `uv run winnow --help` for every command.

## Results so far

Validation reports and EDA for MIND-small and MIND-large are in `results/`, with a summary (row counts, cold-start shares, history semantics) in [docs/DATA.md](docs/DATA.md). The text-encoder bake-off (content-cosine baseline on the validation split) chose MiniLM-L6-v2 over bge-small-en-v1.5 on both datasets: nDCG@10 0.375 vs 0.366 on MIND-large, with results in `results/metrics/encoder_bakeoff_mind-{small,large}.json` and a breakdown by seen and new articles in DATA.md. Baselines on the validation split (MIND-large, nDCG@10 with 95% cluster-bootstrap intervals over users): content-cosine 0.375 [0.374, 0.376], popularity 0.285, BPR-MF 0.271 ± 0.001 over 3 seeds, random 0.265. Popularity with live as-of counts from the previous 24 hours, a separate setting, reaches 0.363. All tables, slices, retrieval recall, diversity and calibration are in [docs/RESULTS.md](docs/RESULTS.md), and the protocol is in [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md).

## Data license

MIND is used under the Microsoft Research License for non-commercial research. This repository contains no MIND data: only code, synthetic fixtures, file checksums and aggregate statistics.

## License

[MIT](LICENSE)
