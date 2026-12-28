# Winnow

**A two-stage news recommender, from raw logs to a phone-first reader app.** Two-tower retrieval with approximate nearest-neighbour search finds a few hundred candidates, a deep ranker scores them, and a re-ranker keeps the page varied and leaves room for new stories. The models are trained and evaluated offline on Microsoft's [MIND](https://msnews.github.io/) dataset, then served live on real RSS news with features that update as readers click.

![The Winnow feed: a large lead story, two side stories and a grid below, each with "Why this?" and "Not interested"](docs/media/feed.png)

<table>
<tr>
<td width="50%" align="center"><img src="docs/media/walkthrough-feed.gif" width="300" alt="Picking three topics, getting a feed, and opening Why this?"><br><sub>Pick topics, get a feed, ask <b>Why this?</b></sub></td>
<td width="50%" align="center"><img src="docs/media/walkthrough-results.gif" width="300" alt="Switching between For you and Popular, then scrolling the Results page"><br><sub>Compare with <b>Popular</b>, then the offline <b>Results</b></sub></td>
</tr>
</table>

<sub>Screenshots and clips come from the app's sample mode, which runs on invented stories and readers. The offline results it shows are the real ones.</sub>

## Contents

- [Status](#status)
- [Results](#results)
- [How a feed is built](#how-a-feed-is-built)
- [The reader app](#the-reader-app)
- [Features](#features)
- [Getting started](#getting-started)
- [Limitations](#limitations)
- [Documentation](#documentation)

## Status

Complete. The whole system runs locally with one `docker compose up`, and is covered by unit tests, a compose integration test, browser tests at a phone viewport, a contract check between the services and a training/serving skew check. There is no public deployment and no live experiment. [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) walks through a two-minute demo.

## Results

On the MIND-large test split, a day the models never saw (means over 3 seeds, 95% cluster-bootstrap intervals over users):

| | nDCG@10 | AUC |
|---|---|---|
| **Winnow ranker, features updated as events arrive** | **0.476** [0.475, 0.477] | 0.732 |
| Winnow ranker, features frozen per impression | 0.454 [0.453, 0.455] | 0.708 |
| Popularity with live 24 h counts | 0.404 [0.403, 0.405] | |
| Content-cosine (text similarity to the history) | 0.394 [0.393, 0.395] | |
| BPR matrix factorisation | 0.314 [0.313, 0.315] | |
| Random | 0.287 | |

- **18% better than the strongest baseline.** The ranker beats live popularity by 0.072 nDCG@10 [0.071, 0.073] and content-cosine by 0.082 [0.082, 0.083], paired per impression.
- **End to end**, retrieving 500 from the whole day's pool, ranking and re-ranking puts 3.4% of clicks in the top 10, against 0.9% for retrieval order alone.
- **New readers** do well from the start: a user with no history scores 0.378 and one with five clicks 0.434. Picking topics at sign-up gives 0.392.
- **Variety is cheap:** the re-ranker keeps 97.8% of the ranker's nDCG@10.
- **Calibrated:** predicted click chances have an expected calibration error of 0.005.

The app's Results page draws the same numbers:

![The Results page: ranking quality bars, the new-reader curve and the variety trade-off](docs/media/results.png)

Every table, slice and figure is in [docs/RESULTS.md](docs/RESULTS.md), the protocol in [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md), and the model's limits in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## How a feed is built

```
          offline (ml/, winnow CLI)                       online (services/, apps/)
MIND ─► prepare ─► features ─► two-tower ─► HNSW ┐
                           └─► ranker ─► calibrate├─► recsvc (FastAPI) ◄── api (Express) ◄── web (React)
                                                  │        ▲                  │
RSS feeds ─► ingest ─► embed + classify ──────────┘   Redis features ◄── featurizer ◄── events
                                                                              │
                                                     Postgres (articles, events, feed logs)
```

Each request to the model server runs four steps, in about 45 to 75 ms on a laptop CPU:

1. **Candidates.** The reader's history goes through the user tower, and an HNSW index returns the nearest live stories. Fresh stories, trending stories and the best stories from each of the reader's topics join them, 500 to 600 in all.
2. **Ranking.** A ranker with target attention over the history (DIN-style), a DCN-v2 cross network and an MLP scores every candidate from features that are seconds old: how often each story and topic was shown and clicked, and how close its text is to what the reader opened.
3. **Re-ranking.** Near-duplicates go, MMR trades a little score for variety, and no topic may take more than 3 of any 10 places. Two places in each ten go to Thompson-sampled exploration of new stories.
4. **Explanation.** Every step is logged, so "Why this?" can show where the story stood at each stage, what found it, and which stories it resembles.

![Why this? beside the feed: the story's place at each step on a log scale, time spent per stage, and the stories it resembles](docs/media/why-this.png)

The same feature code (`packages/py/winnow_core`) builds the training tables offline, updates the live features and serves them, and a skew check replays the event log to confirm that served features match, value for value. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains every part in plain language.

## The reader app

Phone first, with a light and a dark theme. Nothing is stored until the reader agrees, the identity is an anonymous cookie, and every click goes to the publisher.

![Three phone screens: picking topics, the feed, and the lower half of Why this?](docs/media/phone.png)

- **Topics at sign-up** give the model something to start from; clicks take over from there.
- **For you / Popular** switches between the model and a popularity baseline over the same pool, so anyone can compare the two.
- **Why this?** on every personal story, with the funnel, the timings and the stories that led to it.
- **Settings** to change topics, move to another device, reset the history or delete everything.
- **Results** for the offline evaluation and live totals, **How it works** for a plain-language tour, and an **admin** view for ingest, feature lag, latency and the skew check.

<details>
<summary>Dark theme</summary>

![The feed in the dark theme](docs/media/feed-dark.png)

</details>

## Features

- **MIND data pipeline.** Resumable, checksum-verified download; a streaming Polars parser to typed Parquet (articles, impressions, histories, day pools, an event log) with splits by time; validation against the published counts; EDA.
- **Shared feature code.** One implementation of every feature runs in the offline replay, the live featurizer and the model server, so training and serving cannot drift apart unnoticed.
- **Retrieval.** A two-tower model (text-based item tower, transformer user tower, sampled softmax) and an HNSW index tuned for Recall@500 of at least 0.95.
- **Ranking.** Target attention, a DCN-v2 cross network and an MLP over as-of features, with temperature calibration, exported to ONNX.
- **Re-ranking.** Near-duplicate removal, MMR diversity, a cap of 3 stories per category in each block of 10, and Thompson-sampling exploration capped at one pick per category.
- **Live services.** `recsvc` (FastAPI model server), `featurizer` (Redis Stream consumer), `ingest` (RSS every ten minutes, embedding, classification, duplicate detection), the product API (Express 5, Postgres) and the web app (React 19).
- **Graceful fallback.** If the model server misses its 250 ms deadline, the API serves a trending page with the same topic cap, and says so.
- **Privacy.** Consent first, delete-my-data and reset that take effect at once, and only anonymous counts kept for two days afterwards so the skew check stays exact. See [docs/PRIVACY.md](docs/PRIVACY.md).
- **Checks.** Two green gates (lint, format, types, tests), a compose integration test, Playwright browser tests, a generated-types contract between recsvc and the API, and the skew check.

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

### Just look at the app

No models, data or Docker needed: the web app has a sample mode with invented stories.

```bash
pnpm install
pnpm --filter @winnow/web dev:sample   # then open http://localhost:5174
```

Its design system is at `/design-system`.

### Run the whole system

Prerequisites: Git, [uv](https://docs.astral.sh/uv/), Node 22+, pnpm, and Docker Desktop. Python 3.12 is installed by uv.

```bash
uv sync                 # Python workspace (CPU-only torch)
pnpm install            # TypeScript workspace
cp .env.example .env    # then set ADMIN_TOKEN; move ports if 5432 / 6379 are taken
docker compose up -d postgres redis
pnpm run doctor         # checks every prerequisite and prints a PASS/FAIL table
```

The online stack needs an exported model bundle in `models/<MODEL_VERSION>/` (see Training below). Then:

```bash
docker compose up -d --build
```

This starts Postgres, Redis, the migrations, recsvc, the featurizer, ingest, the API and the web app. Open http://localhost:8080 (on a phone on the same network, or with the browser's device toolbar). Ingest fills the pool from `config/feeds.yaml` over the first few minutes; the admin page (`/admin`, with `ADMIN_TOKEN`) shows its progress.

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

## Limitations

- **Offline evidence only.** The gains are measured on MIND's logs. The live app has a handful of readers, so its click rates show the system running, not that it wins.
- **Laptop-sized throughput.** A single request takes 44 to 74 ms, but at 100 requests a second the model server saturates on a laptop CPU; the ranker's cost grows with the candidate count. See [docs/SERVING.md](docs/SERVING.md).
- **Occasional fallbacks.** Under bursts, some feeds miss the 250 ms deadline and the reader gets the trending page for that request.
- **English feeds and MIND's categories.** Live stories are classified into the categories the models were trained on.

## Documentation

- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): every part of the system in plain language.
- [docs/RESULTS.md](docs/RESULTS.md) and [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md): offline results and how they were measured.
- [docs/SERVING.md](docs/SERVING.md): the model server, its API and latency measurements.
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md): data, intended use, metrics and limitations.
- [docs/DECISIONS.md](docs/DECISIONS.md): every design decision and why.
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md): a two-minute demo of the live system.
- [docs/PRIVACY.md](docs/PRIVACY.md) and [docs/FEEDS_TERMS.md](docs/FEEDS_TERMS.md): what is collected and which feeds are used.

## Data license

MIND is used under the Microsoft Research License for non-commercial research. This repository contains no MIND data: only code, synthetic fixtures, file checksums and aggregate statistics. Live articles are shown as headline, source and short feed summary, and every click goes to the publisher.

## License

[MIT](LICENSE)
