# Serving: recsvc, the featurizer, ingest and the API

Three Python services turn the exported model bundle (`models/<version>/`) into live feeds.

- **recsvc** (FastAPI + ONNX Runtime) answers `POST /recommend`.
- **featurizer** applies user events from the Redis Stream `events` to the feature state in Redis.
- **ingest** reads the news feeds in `config/feeds.yaml` and stores new articles.

Both use the same feature code as offline training (`winnow_core.features`).

## Running it locally

```powershell
docker compose up -d postgres redis
```

```powershell
pnpm db:migrate
```

```powershell
docker compose up -d --build recsvc featurizer ingest
```

```powershell
winnow serve simulate --users 100 --rounds 3
```

- **Warm-up:** each recsvc worker serves three feeds for a made-up user before it takes requests. A cold worker's first feed takes about 280 ms (first runs of the ONNX graphs and the index search), which would miss the API's 150 ms deadline; later feeds take 50 to 100 ms. Serving a feed writes nothing, so the warm-up leaves no state.
- **`pnpm db:migrate`** applies the API's migrations to `DATABASE_URL`.
- **ingest** fills the pool from live feeds within a few minutes of starting. To work offline instead, `winnow serve seed --source mind-large --limit 3000` loads MIND articles with ingest times spread over the last 60 hours (`--source fixture --version fixture` uses the synthetic test articles). MIND rows stay in the local database and are never committed.
- **`winnow serve simulate`** runs simulated users: each one reads feeds and sends view and click events, which warms up the counters and user histories.

The `.env` file sets the URLs and ports. See `.env.example`.

## Endpoints (recsvc, port 8000)

| Endpoint | What it does |
|---|---|
| `POST /recommend` | `{request_id, user_id, n=20, mode: "winnow" \| "baseline", exclude_ids[], topics[]}`. Returns the items (article id, position, source, score, `p_click`, exploration flag and probability), the timings of each stage, the model version, the request time (`as_of`) and when the article and category counters behind the features were read (`counters_as_of`, from a copy refreshed every 5 s). About 5% of items (`feature_log_rate`, or the `FEATURE_LOG_RATE` environment variable) also carry their raw feature vector, for logging and the skew check. |
| `POST /onboard` | `{user_id, topics[]}`. Seeds a new user's pseudo-history with the most clicked active articles of each chosen topic and returns them with the time it stamped them (`as_of`), which the API stores for the skew check. Does nothing for a user it already knows. |
| `GET /explain/{request_id}/{article_id}` | Why an article was shown: its source, retrieval rank and cosine, ranker rank, `p_click`, the two history articles whose text is closest to it (each marked `read` or `topic`, an onboarding pick), how far re-ranking moved it, exploration, and the funnel counts. Stored for 24 hours. |
| `GET /health` | Ready when the model is loaded and Redis answers. Also reports catalog and index sizes. |
| `GET /metrics` | Prometheus metrics: a latency histogram per stage, request and error counts, candidates per request, index and catalog sizes. |
| `POST /admin/reload` | `{version}`, with `Authorization: Bearer <ADMIN_TOKEN>`. Loads another bundle, recomputes item vectors for every stored article, rebuilds the index and swaps everything at once. |

The featurizer exports its own metrics on port 8001: events applied, duplicates skipped, malformed events, and lag.

## What happens in one request

1. **State.** One Redis round trip fetches the user's state, the articles they saw in the last 24 hours, the ones they hid, and their per-category counters.
2. **User tower.** Computes the retrieval user vector from the newest 50 history articles.
3. **Candidates.** Takes the HNSW top `ann` (400); for each of the reader's `topics_max` (6) most frequent history topics, onboarding picks included, its best `topic` (20) active articles by the same retrieval score; the `fresh` newest articles (50); and the `trending` list (50). It removes anything inactive, already read, seen or hidden. The per-topic quota is there because one user vector leans to the reader's biggest topic: a reader who chose money, travel and cars got 256 finance candidates and 6 car ones, and never saw a car story.
4. **Features.** The shared as-of feature code, then the ranker's standardization. Article metadata comes from memory. Article and category counters come from a copy refreshed from Redis every 5 seconds.
5. **Ranker.** One ONNX batch, calibrated to a click probability.
6. **Re-rank.** The top 50 go through duplicate removal and MMR with the category cap (λ from `config/rerank.yaml`). The best few candidates of each category below the top 50 (enough to fill the cap on a page) form a reserve: MMR takes from it only when nothing in the top 50 fits the cap, so a top 50 of one topic still gives a mixed page. Then Thompson sampling fills positions 4 and 9 of each block of 10 with fresh articles, at most one per category, and the cap is checked again on the merged page: a ranked article over the cap swaps with the next ranked one whose category has room, and exploration picks keep their slots.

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

## Ingestion (M8)

The ingest worker reads every feed in `config/feeds.yaml` with `terms_ok: true`. `docs/FEEDS_TERMS.md` records the basis for each feed.

**One fetch:**

1. Every 10 minutes (±10%) per feed, it sends a conditional GET (`If-None-Match` / `If-Modified-Since`) with a fixed generic User-Agent and a 20 s timeout. Feeds larger than 5 MB are refused.
2. After a failure it waits 20 minutes, then 40, and so on up to 6 hours, honouring `Retry-After`.
3. It parses the feed with feedparser. Each link is canonicalized (lowercase scheme and host, no fragment, no tracking parameters such as `utm_*`) and keyed by its SHA-1.
4. It skips entries that:
   - have no link or no title;
   - repeat a link already in the same fetch;
   - were published more than 72 hours ago;
   - are not in Latin script.
5. It drops links already stored, then embeds `title + summary` with the encoder named in the bundle's `text_encoder.json`. A test checks this matches the offline embeddings to within 1e-5.
6. An entry whose text cosine with an article from the last 72 hours is above 0.92 is stored as a near-duplicate (`dup_of`). Near-duplicates are never indexed or recommended.
7. It classifies and stores each entry with both item vectors, then announces the new ids on `articles:new`. recsvc adds them to its index straight away.

**What is stored:**

- the title and the source;
- the summary, if it is 300 characters or less after removing HTML. A longer summary is not cut, so the card shows the title alone. The encoder still sees the full summary.

The worker exports metrics on port 8002: fetches by result, new articles, near-duplicates, skipped entries by reason, and failing feeds. Per-feed health (last success, last error, article count) is kept in the `feeds` table.

**First run, 2026-12-16:** 178 feeds, about 120 publishers.

- In the first 3 minutes the worker stored 2,871 articles, 75 of them near-duplicates.
- Two feeds failed and backed off: one site answered HTTP 429, and one refused the TLS connection.

**24-hour run.** The full stack (ingest, recsvc, featurizer, Postgres, Redis) ran for 28 hours, from 15:35 UTC on 16 December to 19:48 UTC on 17 December:

- **Uptime.** The ingest worker never crashed or restarted and logged no errors.
- **Fetches.** 29,571 in all:
  - 22,466 returned the feed;
  - 6,971 were answered "not modified";
  - 134 failed.
- **Articles.** 13,049 stored. 531 (4.1%) were near-duplicates, which leaves 12,518 that can be recommended, well above the target of 1,000.
- **Rate.** After the first fetch of every feed, new articles arrived at about 290 an hour (178–419 per hour).
- **Skipped entries:**
  - 683,374 links already stored (dropped before embedding);
  - 239,366 entries older than 72 hours;
  - 2,924 not in Latin script;
  - 2,872 repeats within a fetch.
- **Feeds that kept failing.** Three never recovered, and the worker kept backing off:
  - one site answered 403 from the start;
  - one answered 429 from the start;
  - one refused most TLS connections.

  Six others failed briefly (404s, timeouts, DNS errors) and recovered by themselves.
- **One recsvc bug.** The trending refresh failed twice. Both times new articles were being added while it read the catalog, and two of the catalog's arrays briefly had different lengths. New articles now go into a copy of the catalog, which replaces the old one in a single assignment, so a reader sees either the old catalog or the new one, never a mix. A test covers it.

**Category spot check.** 50 stored articles were drawn at random (hash order on the id) and their predicted categories read by hand:

- 46 are sensible (92%).
- The 4 misses: a gas supply deal as `autos`, a podcast round-up as `video`, a national stockpiling advisory as `finance`, and a personal-finance column as `news`. All four had low confidence (0.45–0.70).
- MIND has no separate science or technology category. Those stories are `news` with the subcategory `newsscienceandtechnology`.
- Subcategories are often `other`, because the classifier knows only MIND's 60 most common ones.

## Product API (M9, port 4000)

Express 5 in `apps/api`. Run it with `pnpm --filter @winnow/api dev` (reads the repository's `.env`). Errors are always `{error: {code, message}}`.

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Postgres, Redis and recsvc. 200 with `ok` or `degraded` (recsvc down), 503 when Postgres or Redis is down. |
| `GET /api/topics` | The onboarding topics from `config/topics.yaml`. |
| `POST /api/session` | `{consentVersion, ageConfirmed: true}`. Creates the anonymous user and sets the cookie; returns the existing user if the cookie is already valid. |
| `GET /api/me` · `PUT /api/me/topics` | The current user; change topics. |
| `POST /api/onboarding` | `{topics}` (at least 3). Saves them and asks recsvc to seed a starting history. |
| `GET /api/feed?page=&mode=` | One page of 20 cards. `mode` is `winnow` (default) or `baseline`. Logs `feed_requests` and `feed_items`. Falls back to trending after 150 ms, without the stories the reader viewed in the last 24 h or hid, and with at most 3 of one category in each block of 10. |
| `POST /api/events` | `{v: "v1", events: [...]}`, up to 100 views, "not interested" or returns. Stored once per event id, then streamed to the featurizer. |
| `GET /r/:articleId?req=&pos=` | Logs the click and redirects to the article's stored URL (http or https only). |
| `GET /api/explain/:requestId/:articleId` | recsvc's explanation, for the user who received that feed. |
| `POST /api/device-code` · `POST /api/device-code/claim` | Move the identity to another device with a one-time code. |
| `POST /api/me/reset` | Forget history and topics, keep the session. |
| `DELETE /api/me` | Delete all of the user's data in Postgres and Redis, and the cookie. |
| `GET /api/results` | Offline result files plus live aggregates (counts, click rate by mode). |
| `GET /api/admin/overview` · `/users` · `/feeds`, `POST /api/admin/users/:id/demo` | Dashboard data. Needs `Authorization: Bearer <ADMIN_TOKEN>`. |

**Limits:** 60 feed requests and 300 events a minute per user, 1,200 requests a minute per IP, 10 device-code claims a minute per IP, 100 KB per request body.

**Tests** (`pnpm --filter @winnow/api test`) run against the test database and the test Redis named by `PG_TEST_URL` and `REDIS_TEST_URL` (from `.env`), with a fake recsvc. They skip when those are unreachable, or fail when `WINNOW_REQUIRE_SERVICES=1`.

