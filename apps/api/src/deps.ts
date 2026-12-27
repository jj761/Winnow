/** Everything a route needs, built once at startup and passed in, so tests can swap parts. */
import { readFileSync } from 'node:fs';

import type { Topic } from '@winnow/shared';
import pg from 'pg';
import { createClient } from 'redis';
import { parse as parseYaml } from 'yaml';
import { z } from 'zod';

import type { Config } from './config.js';
import { RateLimiter } from './ratelimit.js';
import { createRecsvc, type Recsvc } from './recsvc.js';

export const makeRedis = (url: string) => createClient({ url });
export type Redis = ReturnType<typeof makeRedis>;

export interface Deps {
  config: Config;
  db: pg.Pool;
  redis: Redis;
  recsvc: Recsvc;
  limiter: RateLimiter;
  topics: Topic[];
}

const TopicsFile = z.object({
  topics: z.array(z.object({ id: z.string().min(1), label: z.string().min(1) })).min(3),
});

export function loadTopics(path: string): Topic[] {
  return TopicsFile.parse(parseYaml(readFileSync(path, 'utf8'))).topics;
}

export async function createDeps(config: Config): Promise<Deps> {
  const db = new pg.Pool({ connectionString: config.databaseUrl, max: 10 });
  const redis = makeRedis(config.redisUrl);
  redis.on('error', () => {
    // node-redis reconnects by itself; health checks and callers report the outage.
  });
  await redis.connect();
  return {
    config,
    db,
    redis,
    recsvc: createRecsvc(config.recsvcUrl, config.recsvcTimeoutMs),
    limiter: new RateLimiter(),
    topics: loadTopics(config.topicsFile),
  };
}

/** Runs `fn` inside one transaction on one pooled connection. */
export async function transaction<T>(
  deps: Pick<Deps, 'db'>,
  fn: (client: pg.PoolClient) => Promise<T>,
): Promise<T> {
  const client = await deps.db.connect();
  try {
    await client.query('BEGIN');
    const out = await fn(client);
    await client.query('COMMIT');
    return out;
  } catch (err) {
    await client.query('ROLLBACK');
    throw err;
  } finally {
    client.release();
  }
}

export async function closeDeps(deps: Deps): Promise<void> {
  deps.limiter.close();
  await deps.redis.close();
  await deps.db.end();
}
