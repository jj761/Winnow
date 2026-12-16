# Serving: recsvc and the featurizer

Two Python services turn the exported model bundle (`models/<version>/`) into live feeds.

- **recsvc** (FastAPI + ONNX Runtime) answers `POST /recommend`.
- **featurizer** applies user events from the Redis Stream `events` to the feature state in Redis.

Both use the same feature code as offline training (`winnow_core.features`).

## Running it locally

```powershell
docker compose up -d postgres redis
```

```powershell
pnpm db:migrate
```

```powershell
winnow serve seed --source mind-large --limit 3000
```

```powershell
docker compose up -d --build recsvc featurizer
```

```powershell
winnow serve simulate --users 100 --rounds 3
```

- **`pnpm db:migrate`** applies the API's migrations to `DATABASE_URL`.
- **`winnow serve seed`** loads articles into Postgres. It spreads their ingest times over the last 60 hours, so they behave like a live pool. `--source fixture --version fixture` uses the synthetic test articles instead. MIND rows stay in the local database and are never committed. The live ingest worker (M8) replaces this step.
- **`winnow serve simulate`** runs simulated users: each one reads feeds and sends view and click events, which warms up the counters and user histories.

The `.env` file sets the URLs and ports. See `.env.example`.

## Endpoints (recsvc, port 8000)

| Endpoint | What it does |
|---|---|
| `POST /recommend` | `{request_id, user_id, n=20, mode: "winnow" \| "baseline", exclude_ids[], topics[]}`. Returns the items (article id, position, source, score, `p_click`, exploration flag and probability), the timings of each stage, the model version and the request time (`as_of`). About 5% of items also carry their raw feature vector, for logging. |
| `POST /onboard` | `{user_id, topics[]}`. Seeds a new user's pseudo-history with the most clicked active articles of each chosen topic. Does nothing for a user it already knows. |
| `GET /explain/{request_id}/{article_id}` | Why an article was shown: its source, retrieval rank and cosine, ranker rank, `p_click`, the two history articles with the highest attention weights, how far re-ranking moved it, exploration, and the funnel counts. Stored for 24 hours. |
| `GET /health` | Ready when the model is loaded and Redis answers. Also reports catalog and index sizes. |
| `GET /metrics` | Prometheus metrics: a latency histogram per stage, request and error counts, candidates per request, index and catalog sizes. |
| `POST /admin/reload` | `{version}`, with `Authorization: Bearer <ADMIN_TOKEN>`. Loads another bundle, recomputes item vectors for every stored article, rebuilds the index and swaps everything at once. |

The featurizer exports its own metrics on port 8001: events applied, duplicates skipped, malformed events, and lag.

## What happens in one request

1. **State.** One Redis round trip fetches the user's state, the articles they saw in the last 24 hours, the ones they hid, and their per-category counters.
2. **User tower.** Computes the retrieval user vector from the newest 50 history articles.
3. **Candidates.** Takes the HNSW top `ann` (400), the `fresh` newest articles (50) and the `trending` list (50). It removes anything inactive, already read, seen or hidden.
4. **Features.** The shared as-of feature code, then the ranker's standardization. Article metadata comes from memory. Article and category counters come from a copy refreshed from Redis every 5 seconds.
5. **Ranker.** One ONNX batch, calibrated to a click probability.
6. **Re-rank.** The top 50 go through duplicate removal and MMR with the category cap (λ from `config/rerank.yaml`). Then Thompson sampling fills positions 4 and 9 of each block of 10 with fresh articles.

The explanation is written to Redis after the response has been sent.

## Load test (M7)

Setup:

- **Machine:** Lenovo laptop, Intel i7-1255U (2 performance + 8 efficiency cores, 12 threads), 15.7 GB RAM, Windows 11. Docker Desktop on WSL2 gives its VM 11 CPUs.
- **Background load:** other applications used about 40% of the CPU throughout the runs, and the clock stayed around 1.7 GHz on the Balanced power plan.
- **Service:** recsvc runs in Docker with 8 worker processes. Each worker uses single-threaded ONNX Runtime, BLAS and faiss, with at most 2 requests in flight.
- **Data:** 3,000 MIND-large articles. 70% of requests come from users with history and 30% from new users.
- **Tool:** k6 (`deploy/k6/recsvc.js`) runs inside the Docker network at a constant arrival rate, after a 30-second warm-up.

Latency of a single request with no other load, using the default 500 candidates:

| Stage | Time |
|---|---|
| ranker | 30–48 ms |
| features | 4–7 ms |
| re-rank | 3–5 ms |
| state, user tower, candidates | 2–3 ms each |
| **total** | **44–74 ms** |

Under load:

| Candidates | Rate | p50 | p99 |
|---|---|---|---|
| 500 | 20 req/s | 51 ms | 215 ms |
| 500 | 100 req/s | saturated (about 60 req/s served) | seconds |
| 300 | 40 req/s | 48 ms | 601 ms |
| 300 | 100 req/s | saturated (about 77 req/s served) | seconds |
| 200 | 40 req/s | 29 ms | 75 ms |
| 200 | 100 req/s | 371 ms | 1.99 s |

**The target of p99 under 50 ms at 100 req/s is not met on this laptop.**

The ranker's dense layers dominate the cost, and the cost grows with the number of candidates. Under load the service is CPU-bound and has about 6 free cores. The candidate count is the lever (`config/serving.yaml`), and lowering it reduces recall. With the retrieval model on the MIND validation day pool, recall is 0.231 at 500 candidates, 0.131 at 200 and 0.082 at 100. Live pools are smaller than MIND's day pool, so the same depth covers a larger share of them.

Two speed-ups were measured and adopted:

- **Rearranged attention graph:** the same function computed with the per-pair work factored out. It is about 1.6× faster, and its logits differ from PyTorch by at most 1.5e-5.
- **One Thompson draw matrix per request:** instead of one per exploration slot.

One was measured and rejected:

- **8-bit weights:** 1.6× faster, but the logits move by up to 0.27. Using it would require re-evaluating the model.
