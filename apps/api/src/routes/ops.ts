/** Health, public results, and the token-gated admin dashboard data. */
import { timingSafeEqual } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { Router, type RequestHandler } from 'express';
import { z } from 'zod';

import type { Deps } from '../deps.js';
import { ApiError, notFound, parse } from '../errors.js';
import { isUuid } from '../session.js';
import { STREAM } from '../userdata.js';

/** Offline result files served to /results (aggregates only; MIND rows never leave the repo). */
export const RESULT_FILES = [
  'winnow_mind-large_test',
  'baselines_mind-large_test',
  'cold_start_mind-large_test',
  'rerank_mind-large_test_O',
  'e2e_mind-large_test_O',
  'ann_mind-large',
] as const;

class ResultsCache {
  private cache = new Map<string, { mtimeMs: number; data: unknown }>();
  constructor(private readonly dir: string) {}

  async read(name: string): Promise<unknown> {
    const path = join(this.dir, `${name}.json`);
    let mtimeMs: number;
    try {
      mtimeMs = (await stat(path)).mtimeMs;
    } catch {
      return null;
    }
    const hit = this.cache.get(name);
    if (hit !== undefined && hit.mtimeMs === mtimeMs) return hit.data;
    const data: unknown = JSON.parse(await readFile(path, 'utf8'));
    this.cache.set(name, { mtimeMs, data });
    return data;
  }
}

function adminOnly(token: string): RequestHandler {
  const expected = Buffer.from(`Bearer ${token}`);
  return (req, _res, next) => {
    const got = Buffer.from(req.get('authorization') ?? '');
    const ok = got.length === expected.length && timingSafeEqual(got, expected);
    next(ok ? undefined : new ApiError(401, 'admin_only', 'admin token required'));
  };
}

async function safely<T>(fn: () => Promise<T>): Promise<T | null> {
  try {
    return await fn();
  } catch {
    return null;
  }
}

export function opsRoutes(deps: Deps): Router {
  const r = Router();
  const results = new ResultsCache(deps.config.resultsDir);

  r.get('/health', async (_req, res) => {
    const db = (await safely(() => deps.db.query('SELECT 1'))) !== null;
    const redis = (await safely(() => deps.redis.ping())) === 'PONG';
    const rec = await safely(() => deps.recsvc.health());
    const recsvc = rec !== null && rec['ready'] === true;
    const ok = db && redis;
    res.status(ok ? 200 : 503).json({
      status: ok ? (recsvc ? 'ok' : 'degraded') : 'down',
      service: 'winnow-api',
      db,
      redis,
      recsvc,
      modelVersion: rec?.['model_version'] ?? null,
    });
  });

  r.get('/results', async (_req, res) => {
    const offline: Record<string, unknown> = {};
    for (const name of RESULT_FILES) offline[name] = await results.read(name);
    const { rows } = await deps.db.query<{
      users: string;
      articles: string;
      feeds: string;
      clicks: string;
    }>(
      `SELECT (SELECT count(*) FROM users) AS users,
              (SELECT count(*) FROM articles WHERE dup_of IS NULL AND expires_at > now()) AS articles,
              (SELECT count(*) FROM feed_requests) AS feeds,
              (SELECT count(*) FROM events WHERE type = 'click') AS clicks`,
    );
    const byMode = await deps.db.query<{ mode: string; served: string; clicked: string }>(
      `SELECT r.mode, count(*) AS served,
              count(*) FILTER (WHERE EXISTS (
                SELECT 1 FROM events e
                 WHERE e.request_id = i.request_id AND e.article_id = i.article_id
                   AND e.type = 'click')) AS clicked
         FROM feed_items i JOIN feed_requests r ON r.id = i.request_id
        GROUP BY r.mode`,
    );
    const live = rows[0]!;
    res.json({
      offline,
      live: {
        users: Number(live.users),
        liveArticles: Number(live.articles),
        feedRequests: Number(live.feeds),
        clicks: Number(live.clicks),
        ctrByMode: Object.fromEntries(
          byMode.rows.map((m) => [
            m.mode,
            {
              served: Number(m.served),
              clicked: Number(m.clicked),
              ctr: Number(m.served) > 0 ? Number(m.clicked) / Number(m.served) : null,
            },
          ]),
        ),
      },
    });
  });

  const admin = Router();
  admin.use(adminOnly(deps.config.adminToken));

  admin.get('/overview', async (_req, res) => {
    const q = async <T extends object>(sql: string): Promise<T> =>
      (await deps.db.query<T>(sql)).rows[0]!;
    const users = await q<Record<string, string>>(
      `SELECT count(*) AS total,
              count(*) FILTER (WHERE is_demo) AS demo,
              count(*) FILTER (WHERE cardinality(topics) > 0) AS onboarded,
              (SELECT count(DISTINCT user_id) FROM events WHERE at > now() - interval '24 hours')
                AS active_24h
         FROM users`,
    );
    const events = await deps.db.query<{ type: string; n: string }>(
      `SELECT type, count(*) AS n FROM events WHERE at > now() - interval '24 hours'
        GROUP BY type ORDER BY type`,
    );
    const feeds = await q<Record<string, string | number | null>>(
      `SELECT count(*) AS requests_24h,
              avg(fallback::int) AS fallback_rate,
              percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'total')::float) AS recsvc_p50,
              percentile_cont(0.95) WITHIN GROUP (ORDER BY (timings->>'total')::float) AS recsvc_p95,
              percentile_cont(0.99) WITHIN GROUP (ORDER BY (timings->>'total')::float) AS recsvc_p99,
              percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'api_total')::float) AS api_p50,
              percentile_cont(0.99) WITHIN GROUP (ORDER BY (timings->>'api_total')::float) AS api_p99
         FROM feed_requests WHERE at > now() - interval '24 hours'`,
    );
    const ingest = await q<Record<string, string | null>>(
      `SELECT (SELECT count(*) FROM feeds WHERE enabled) AS feeds_enabled,
              (SELECT count(*) FROM feeds WHERE enabled AND last_error IS NOT NULL) AS feeds_failing,
              (SELECT max(last_ok_at) FROM feeds) AS last_fetch_ok,
              (SELECT count(*) FROM articles WHERE first_ingested_at > now() - interval '1 hour')
                AS articles_1h,
              (SELECT count(*) FROM articles WHERE dup_of IS NULL AND expires_at > now())
                AS live_pool`,
    );
    const skew = await deps.db.query(
      `SELECT at, n_values, max_abs_diff, pass_rate, ok FROM skew_checks ORDER BY at DESC LIMIT 1`,
    );
    const featurizer = await safely(async () => {
      const groups = await deps.redis.xInfoGroups(STREAM);
      const g = groups.find((x) => x.name === 'featurizer');
      return g === undefined ? null : { pending: g.pending, lag: g.lag ?? null };
    });
    const rec = await safely(() => deps.recsvc.health());
    const num = (v: unknown) => (v === null || v === undefined ? null : Number(v));
    res.json({
      users: Object.fromEntries(Object.entries(users).map(([k, v]) => [k, Number(v)])),
      events24h: Object.fromEntries(events.rows.map((e) => [e.type, Number(e.n)])),
      feed: Object.fromEntries(Object.entries(feeds).map(([k, v]) => [k, num(v)])),
      ingest: {
        feedsEnabled: num(ingest['feeds_enabled']),
        feedsFailing: num(ingest['feeds_failing']),
        lastFetchOk: ingest['last_fetch_ok'],
        articles1h: num(ingest['articles_1h']),
        livePool: num(ingest['live_pool']),
      },
      featurizer,
      skew: skew.rows[0] ?? null,
      recsvc: rec,
    });
  });

  admin.get('/feeds', async (_req, res) => {
    const { rows } = await deps.db.query(
      `SELECT id, name, enabled, last_ok_at, last_error, articles_total
         FROM feeds ORDER BY (last_error IS NULL), name`,
    );
    res.json({ feeds: rows });
  });

  admin.get('/users', async (_req, res) => {
    const { rows } = await deps.db.query(
      `SELECT u.id, u.created_at, u.is_demo, cardinality(u.topics) AS n_topics,
              (SELECT count(*) FROM events e WHERE e.user_id = u.id)::int AS n_events
         FROM users u ORDER BY u.created_at DESC LIMIT 100`,
    );
    res.json({ users: rows });
  });

  admin.post('/users/:id/demo', async (req, res) => {
    const id = req.params['id'];
    const { isDemo } = parse(z.object({ isDemo: z.boolean() }), req.body);
    if (!isUuid(id)) throw notFound('no such user');
    const { rowCount } = await deps.db.query(`UPDATE users SET is_demo = $2 WHERE id = $1`, [
      id,
      isDemo,
    ]);
    if (!rowCount) throw notFound('no such user');
    res.json({ id, isDemo });
  });

  r.use('/admin', admin);
  return r;
}
