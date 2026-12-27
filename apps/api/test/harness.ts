/**
 * Test harness: the test Postgres (its name must end in _test; the public schema is rebuilt
 * from the migrations), the test Redis (flushed only if empty or carrying our marker key), and
 * a fake recsvc on a random local port whose behaviour each test sets.
 *
 * Without reachable services the suites skip, unless WINNOW_REQUIRE_SERVICES=1, which makes
 * them fail instead.
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { fileURLToPath } from 'node:url';

import pg from 'pg';

import { loadConfig, REPO_ROOT } from '../src/config.js';
import { loadTopics, makeRedis, type Deps, type Redis } from '../src/deps.js';
import { RateLimiter } from '../src/ratelimit.js';
import { createRecsvc } from '../src/recsvc.js';

const envFile = `${REPO_ROOT}.env`;
if (existsSync(envFile)) process.loadEnvFile(envFile); // never overrides variables already set

export const PG_URL =
  process.env['PG_TEST_URL'] ?? 'postgres://winnow:winnow@localhost:5432/winnow_test';
export const REDIS_URL = process.env['REDIS_TEST_URL'] ?? 'redis://localhost:6379/15';
const REDIS_MARKER = 'winnow:test-db';
export const ADMIN = 'test-admin-token';

async function reachable(): Promise<string | null> {
  const client = new pg.Client({ connectionString: PG_URL, connectionTimeoutMillis: 3000 });
  try {
    await client.connect();
    await client.end();
  } catch {
    return `Postgres not reachable at ${PG_URL}`;
  }
  const r = makeRedis(REDIS_URL);
  r.on('error', () => {});
  try {
    await Promise.race([
      r.connect(),
      new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), 3000)),
    ]);
    await r.close();
  } catch {
    return `Redis not reachable at ${REDIS_URL}`;
  }
  return null;
}

const problem = await reachable();
if (problem !== null) {
  const msg = `${problem} (start them with \`docker compose up -d postgres redis\`)`;
  if (process.env['WINNOW_REQUIRE_SERVICES'] === '1') throw new Error(msg);
  console.warn(`\n  SKIPPING API service tests: ${msg}\n`);
}
export const servicesUp = problem === null;

export function migrationSql(): string[] {
  const dir = fileURLToPath(new URL('../drizzle/', import.meta.url));
  return readdirSync(dir)
    .filter((f) => f.endsWith('.sql'))
    .sort()
    .flatMap((f) => readFileSync(`${dir}${f}`, 'utf8').split('--> statement-breakpoint'))
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

export async function resetDatabase(pool: pg.Pool): Promise<void> {
  const { rows } = await pool.query<{ name: string }>('SELECT current_database() AS name');
  if (!rows[0]?.name.endsWith('_test')) {
    throw new Error(`${PG_URL} is not a *_test database; refusing to reset it`);
  }
  await pool.query('DROP SCHEMA public CASCADE');
  await pool.query('CREATE SCHEMA public');
  for (const stmt of migrationSql()) await pool.query(stmt);
}

export async function resetRedis(redis: Redis): Promise<void> {
  if ((await redis.dbSize()) > 0 && !(await redis.exists(REDIS_MARKER))) {
    throw new Error(`${REDIS_URL} is not empty and has no ${REDIS_MARKER} key; refusing to flush`);
  }
  await redis.flushDb();
  await redis.set(REDIS_MARKER, '1');
}

// ------------------------------------------------------------------ fake recsvc
export type FakeMode = 'ok' | 'slow' | 'error';

export class FakeRecsvc {
  mode: FakeMode = 'ok';
  /** Article ids /recommend returns, in order (minus exclude_ids). */
  articles: number[] = [];
  recommendCalls: Array<Record<string, unknown>> = [];
  onboardCalls: Array<Record<string, unknown>> = [];
  explanations = new Map<string, Record<string, unknown>>();
  private server: Server | null = null;
  url = '';

  async start(): Promise<void> {
    this.server = createServer((req, res) => {
      let raw = '';
      req.on('data', (c: Buffer) => (raw += c.toString()));
      req.on('end', () => {
        const send = (status: number, body: unknown) => {
          res.writeHead(status, { 'content-type': 'application/json' });
          res.end(JSON.stringify(body));
        };
        if (this.mode === 'error') return send(500, { detail: 'boom' });
        const delay = this.mode === 'slow' ? 400 : 0;
        setTimeout(() => {
          if (res.destroyed) return;
          const url = req.url ?? '';
          if (url === '/recommend') {
            const body = JSON.parse(raw) as {
              request_id: string;
              n: number;
              exclude_ids: number[];
            };
            this.recommendCalls.push(body);
            const skip = new Set(body.exclude_ids);
            const ids = this.articles.filter((a) => !skip.has(a)).slice(0, body.n);
            return send(200, {
              request_id: body.request_id,
              model_version: 'test',
              as_of: 1_800_000_100.5,
              counters_as_of: 1_800_000_097.25,
              pool_size: this.articles.length,
              n_candidates: ids.length,
              feature_names: ['f1', 'f2'],
              items: ids.map((id, i) => ({
                article_id: id,
                position: i,
                source: i === 3 ? 'explore' : 'ann',
                score: 1 - i / 100,
                p_click: 0.1,
                explore: i === 3,
                explore_prob: i === 3 ? 0.2 : null,
                features: i === 0 ? [1.5, null] : null,
              })),
              timings_ms: { total: 12.5, ranker: 8 },
            });
          }
          if (url === '/onboard') {
            const body = JSON.parse(raw) as Record<string, unknown>;
            this.onboardCalls.push(body);
            return send(200, { user_id: body['user_id'], seeded: [1, 2], as_of: 1_800_000_000.25 });
          }
          if (url.startsWith('/explain/')) {
            const [, , rid, aid] = url.split('/');
            const out = this.explanations.get(`${rid}/${aid}`);
            return out ? send(200, out) : send(404, { detail: 'none' });
          }
          if (url === '/health') return send(200, { ready: true, model_version: 'test' });
          send(404, { detail: 'no route' });
        }, delay);
      });
    });
    await new Promise<void>((resolve) => this.server!.listen(0, '127.0.0.1', resolve));
    this.url = `http://127.0.0.1:${(this.server!.address() as AddressInfo).port}`;
  }

  reset(): void {
    this.mode = 'ok';
    this.articles = [];
    this.recommendCalls = [];
    this.onboardCalls = [];
    this.explanations.clear();
  }

  async stop(): Promise<void> {
    this.server?.closeAllConnections();
    await new Promise<void>((resolve) => this.server?.close(() => resolve()));
  }
}

// ------------------------------------------------------------------ deps
export interface TestEnv {
  deps: Deps;
  recsvc: FakeRecsvc;
  close(): Promise<void>;
}

export async function makeTestEnv(): Promise<TestEnv> {
  const recsvc = new FakeRecsvc();
  await recsvc.start();
  const config = loadConfig({
    NODE_ENV: 'test',
    DATABASE_URL: PG_URL,
    REDIS_URL: REDIS_URL,
    RECSVC_URL: recsvc.url,
    RECSVC_TIMEOUT_MS: '150',
    ADMIN_TOKEN: ADMIN,
    LOG_LEVEL: 'silent',
  });
  const db = new pg.Pool({ connectionString: PG_URL, max: 5 });
  const redis = makeRedis(REDIS_URL);
  redis.on('error', () => {});
  await redis.connect();
  await resetDatabase(db);
  await resetRedis(redis);
  const deps: Deps = {
    config,
    db,
    redis,
    recsvc: createRecsvc(config.recsvcUrl, config.recsvcTimeoutMs),
    limiter: new RateLimiter(),
    topics: loadTopics(config.topicsFile),
  };
  return {
    deps,
    recsvc,
    async close() {
      deps.limiter.close();
      await redis.flushDb();
      await redis.set(REDIS_MARKER, '1');
      await redis.close();
      await db.end();
      await recsvc.stop();
    },
  };
}

/** Inserts a feed and `n` live articles; returns their ids. */
export async function seedArticles(db: pg.Pool, n: number): Promise<number[]> {
  const feed = await db.query<{ id: number }>(
    `INSERT INTO feeds (name, url, enabled) VALUES ('Test Wire', 'https://feeds.test/rss', true)
     ON CONFLICT (url) DO UPDATE SET name = excluded.name RETURNING id`,
  );
  const ids: number[] = [];
  for (let i = 0; i < n; i++) {
    const { rows } = await db.query<{ id: string }>(
      `INSERT INTO articles (feed_id, url, url_hash, title, summary, category, expires_at)
       VALUES ($1, $2, $3, $4, 'A summary.', 'news', now() + interval '3 days') RETURNING id`,
      [feed.rows[0]!.id, `https://news.test/story/${i}-${Math.random()}`, `h${i}`, `Story ${i}`],
    );
    ids.push(Number(rows[0]!.id));
  }
  return ids;
}
