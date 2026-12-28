# Winnow

A two-stage news recommender: two-tower retrieval with approximate nearest-neighbour search, a deep ranker, and a re-ranker for diversity and exploration. The models are trained and evaluated offline on Microsoft's [MIND](https://msnews.github.io/) dataset, then served live on real RSS news with real-time features, behind a product API and a phone-first web app.

> **Status:** complete. The whole system runs locally with one `docker compose up`, and is covered by unit tests, a compose integration test, browser tests at a phone viewport, a contract check between the services and a training/serving skew check. There is no public deployment and no live experiment. [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) walks through a two-minute demo.

## Headline results

On the MIND-large test split (means over 3 seeds, 95% cluster-bootstrap intervals over users):

| | nDCG@10 | AUC |
|---|---|---|
| Winnow ranker, features updated as events arrive | **0.476** [0.475, 0.477] | 0.732 |
| Winnow ranker, features frozen per impression | 0.454 [0.453, 0.455] | 0.708 |
| Popularity with live 24 h counts | 0.404 [0.403, 0.405] | |
| Content-cosine (text similarity to the history) | 0.394 [0.393, 0.395] | |
| BPR matrix factorisation | 0.314 [0.313, 0.315] | |
| Random | 0.287 | |

The ranker beats content-cosine by 0.082 nDCG@10 [0.082, 0.083] and live popularity by 0.072 [0.071, 0.073], paired per impression. Run end to end (retrieve 500 from the day's pool, rank, re-rank), it puts 3.4% of clicks in the top 10, against 0.9% for retrieval order alone. Calibrated click probabilities have an expected calibration error of 0.005. A user with no history scores 0.378 and one with five clicks 0.434. Every table, slice and figure is in [docs/RESULTS.md](docs/RESULTS.md), the protocol in [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md), and the model's limits in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

Live, a feed takes 44 to 74 ms in the model server on a laptop CPU, and the features it serves match a replay from the logs value for value.

## Features

- **MIND data pipeline.** Resumable, checksum-verified download; a streaming Polars parser to typed Parquet (articles, impressions, histories, day pools, an event log) with splits by time; validation against the published counts; EDA.
- **Shared feature code.** One implementation of every feature (`packages/py/winnow_core`) runs in the offline replay that builds training tables, in the live featurizer and in the model server, so training and serving cannot drift apart unnoticed.
- **Retrieval.** A two-tower model (text-based item tower, transformer user tower, sampled softmax) and an HNSW index tuned for Recall@500 of at least 0.95.
- **Ranking.** DIN-style target attention, a DCN-v2 cross network and an MLP over as-of features, with temperature calibration, exported to ONNX.
- **Re-ranking.** Near-duplicate removal, MMR diversity, a cap of 3 stories per category in each block of 10, and Thompson-sampling exploration of fresh stories.
- **Live services.** `recsvc` (FastAPI model server), `featurizer` (Redis Stream consumer), `ingest` (RSS every ten minutes, embedding, classification, duplicate detection), the product API (Express 5, Postgres) and the web app (React 19).
- **Product.** Consent before anything is stored, anonymous cookie identity, topic onboarding, infinite feed with a "For you" / "Popular" switch, "Why this?" explanations with the funnel and timings, delete-my-data, reset, device transfer, a results page and an admin view.
- **Checks.** Two green gates (lint, format, types, tests), a compose integration test, Playwright browser tests, a generated-types contract between recsvc and the API, and a skew check that replays served features from the logs.

## Architecture

```
          offline (ml/, winnow CLI)                       online (services/, apps/)
MIND ─► prepare ─► features ─► two-tower ─► HNSW ┐
                           └─► ranker ─► calibrate├─► recsvc (FastAPI) ◄── api (Express) ◄── web (React)
                                                  │        ▲                  │
RSS feeds ─► ingest ─► embed + classify ──────────┘   Redis features ◄── featurizer ◄── events
                                                                              │
                                                     Postgres (articles, events, feed logs)
```

| Path | What |
|---|---|
| `packages/py/winnow_core` | Shared Python core: features, text normalization, re-ranking |
| `ml/` | Offline ML (`winnow_ml`) and the `winnow` CLI |
| `services/` | `recsvc` (model server and `winnow-ops`), `ingest`, `featurizer` |
| `apps/api`, `apps/web` | Product API (Express 5, Drizzle schema) and web app (React 19, Vite) |
| `packages/ts/shared` | Shared TypeScript contracts: zod schemas and types generated from recsvc's OpenAPI document |
| `config/` | Encoders, serving and re-ranking settings, feeds, topics |
| `tests/` | Synthetic MIND fixtures, serving fixtures, the compose integration test |
| `results/` | Aggregate metrics, tables and figures |
| `docs/` | Setup, data notes, decisions, explainers, model card |

## Getting started

Prerequisites: Git, [uv](https://docs.astral.sh/uv/), Node 22+, pnpm, and Docker Desktop. Python 3.12 is installed by uv.

```bash
uv sync                 # Python workspace (CPU-only torch)
pnpm install            # TypeScript workspace
cp .env.example .env    # then set ADMIN_TOKEN; move ports if 5432 / 6379 are taken
docker compose up -d postgres redis
pnpm run doctor         # checks every prerequisite and prints a PASS/FAIL table
```

### Run the whole system

The online stack needs an exported model bundle in `models/<MODEL_VERSION>/` (see Training below).

```bash
docker compose up -d --build
```

This starts Postgres, Redis, the migrations, recsvc, the featurizer, ingest, the API and the web app. Open http://localhost:8080 (on a phone on the same network, or with the browser's device toolbar). Ingest fills the pool from `config/feeds.yaml` over the first few minutes; the admin page (`/admin`, with `ADMIN_TOKEN`) shows its progress.

To see only the web app, with sample stories and no services, run `pnpm --filter @winnow/web dev:sample` and open http://localhost:5174. Its design system is at `/design-system`.

Operator commands run inside the recsvc container:

```bash
docker compose exec recsvc winnow-ops skew-check      # served features vs a replay from the logs
docker compose exec recsvc winnow-ops purge-live      # counts what would go; add --yes to delete it
```

### Checks

```bash
uv run winnow check     # ruff, pyright, pytest
pnpm check              # eslint, prettier, tsc, vitest
```

`winnow check` expects Postgres and Redis from `docker compose`. If another stack holds ports 5432 / 6379, point the tests at Winnow's with `PG_TEST_URL` (a database whose name ends in `_test`) and `REDIS_TEST_URL`.

Two longer suites need Docker and the model bundle. Each starts its own throwaway compose project (`docker-compose.test.yml`) against a generated feed:

```bash
uv run pytest -m integration tests/integration -v   # the services end to end, through the API
pnpm e2e                                            # Playwright at a Pixel 7 viewport
```

After changing a recsvc response model, regenerate the contract (the tests fail until you do):

```bash
pnpm gen:types
```

### Training

Everything runs on the synthetic fixture first (`-d mini`). For real MIND, follow [docs/SETUP.md](docs/SETUP.md) (accept the license, get Hugging Face access), then:

```bash
uv run winnow data download -d mind-large
uv run winnow data prepare  -d mind-large
uv run winnow data embed    -d mind-large
uv run winnow train category-clf -d mind-large
uv run winnow features build -d mind-large --setting S
uv run winnow features build -d mind-large --setting O --skip-train
uv run winnow train two-tower -d mind-large --tag no_logq
uv run winnow train ranker -d mind-large --tag O --set setting=O
uv run winnow export -d mind-large --ranker O   # writes models/v1 with its MODEL_CARD.md
```

Evaluation lives under `uv run winnow eval` (baselines, rankers, re-ranking, end to end, cold start). Raw and processed data live under `data/` and models under `models/`; both are git-ignored, and `WINNOW_DATA_DIR` / `WINNOW_MODELS_DIR` move them. Run `uv run winnow --help` for every command and option.

## Documentation

- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): every part of the system in plain language.
- [docs/RESULTS.md](docs/RESULTS.md) and [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md): offline results and how they were measured.
- [docs/SERVING.md](docs/SERVING.md): the model server, its API and latency measurements.
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md): data, intended use, metrics and limitations.
- [docs/DECISIONS.md](docs/DECISIONS.md): every design decision and why.
- [docs/PRIVACY.md](docs/PRIVACY.md) and [docs/FEEDS_TERMS.md](docs/FEEDS_TERMS.md): what is collected and which feeds are used.

## Data license

MIND is used under the Microsoft Research License for non-commercial research. This repository contains no MIND data: only code, synthetic fixtures, file checksums and aggregate statistics. Live articles are shown as headline, source and short feed summary, and every click goes to the publisher.

## License

[MIT](LICENSE)
