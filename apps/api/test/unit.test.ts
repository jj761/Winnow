/** Unit tests that need no services: config, rate limiter, contracts, the app's error shape. */
import { CONSENT_VERSION, EventBatch, SessionRequest, TopicsRequest } from '@winnow/shared';
import request from 'supertest';
import { describe, expect, it } from 'vitest';

import { createApp } from '../src/app.js';
import { loadConfig } from '../src/config.js';
import { loadTopics, type Deps } from '../src/deps.js';
import { RateLimiter } from '../src/ratelimit.js';
import { capPerBlock } from '../src/routes/feed.js';
import { createRecsvc } from '../src/recsvc.js';

const baseEnv = {
  DATABASE_URL: 'postgres://x/y',
  REDIS_URL: 'redis://x',
  ADMIN_TOKEN: 'long-enough',
};

describe('config', () => {
  it('fills defaults and refuses a short admin token', () => {
    const c = loadConfig(baseEnv);
    expect(c).toMatchObject({ recsvcTimeoutMs: 150, port: 4000, env: 'development' });
    expect(() => loadConfig({ ...baseEnv, ADMIN_TOKEN: 'short' })).toThrow(/ADMIN_TOKEN/);
    expect(() => loadConfig({ REDIS_URL: 'redis://x', ADMIN_TOKEN: 'long-enough' })).toThrow(
      /DATABASE_URL/,
    );
  });

  it('loads the onboarding topics', () => {
    const topics = loadTopics(loadConfig(baseEnv).topicsFile);
    expect(topics.length).toBeGreaterThanOrEqual(3);
    expect(topics.map((t) => t.id)).toContain('news');
  });
});

describe('RateLimiter', () => {
  it('allows up to the limit per window, then resets', () => {
    let now = 0;
    const rl = new RateLimiter(1000, () => now);
    expect(rl.take('a', 2)).toBe(true);
    expect(rl.take('a', 2)).toBe(true);
    expect(rl.take('a', 2)).toBe(false);
    expect(rl.take('b', 2)).toBe(true);
    expect(rl.take('c', 5, 6)).toBe(false);
    now = 1000;
    expect(rl.take('a', 2)).toBe(true);
    rl.sweep();
    expect(rl.size).toBe(1);
    rl.close();
  });

  it('keys IPs by a salted hash, never the address', () => {
    const rl = new RateLimiter();
    const k = rl.ipKey('203.0.113.7');
    expect(k).not.toContain('203');
    expect(k).toBe(rl.ipKey('203.0.113.7'));
    expect(new RateLimiter().ipKey('203.0.113.7')).not.toBe(k); // salt differs per process
    rl.close();
  });
});

describe('contracts', () => {
  it('pins consent and requires the age confirmation', () => {
    expect(
      SessionRequest.safeParse({ consentVersion: CONSENT_VERSION, ageConfirmed: true }).success,
    ).toBe(true);
    expect(
      SessionRequest.safeParse({ consentVersion: CONSENT_VERSION, ageConfirmed: false }).success,
    ).toBe(false);
  });

  it('requires three distinct topics', () => {
    expect(TopicsRequest.safeParse({ topics: ['a', 'b'] }).success).toBe(false);
    expect(TopicsRequest.safeParse({ topics: ['a', 'a', 'b'] }).success).toBe(false);
    expect(TopicsRequest.safeParse({ topics: ['a', 'b', 'c'] }).success).toBe(true);
  });

  it('caps return values at the 30-minute window', () => {
    const ev = (value: number) => ({
      v: 'v1',
      events: [{ id: crypto.randomUUID(), type: 'return', articleId: 1, value }],
    });
    expect(EventBatch.safeParse(ev(1800)).success).toBe(true);
    expect(EventBatch.safeParse(ev(1801)).success).toBe(false);
  });
});

describe('app without services', () => {
  it('reports itself down when the database and Redis are unreachable', async () => {
    const config = loadConfig({
      ...baseEnv,
      LOG_LEVEL: 'silent',
      RECSVC_URL: 'http://127.0.0.1:9',
    });
    const failing = () => Promise.reject(new Error('down'));
    const deps = {
      config,
      db: { query: failing },
      redis: { ping: failing },
      recsvc: createRecsvc(config.recsvcUrl, 50),
      limiter: new RateLimiter(),
      topics: [],
    } as unknown as Deps;
    const res = await request(createApp(deps)).get('/api/health');
    expect(res.status).toBe(503);
    expect(res.body).toMatchObject({ status: 'down', db: false, redis: false, recsvc: false });
    deps.limiter.close();
  });
});

describe('fallback category cap', () => {
  const r = (id: number, category: string | null) => ({ id, category });

  it('keeps at most 3 of one topic in each block of 10, best first', () => {
    // Trending order: twelve news stories first, then a few of other topics.
    const ranked = [
      ...Array.from({ length: 12 }, (_, i) => r(i, 'news')),
      ...['sports', 'finance', 'travel', 'autos', 'health', 'tv', 'movies'].map((c, i) =>
        r(100 + i, c),
      ),
    ];
    const ids = capPerBlock(ranked, 10);
    expect(ids.slice(0, 3)).toEqual([0, 1, 2]);
    expect(ids.slice(3)).toEqual([100, 101, 102, 103, 104, 105, 106]);
    const next = capPerBlock(ranked, 20);
    expect(next.slice(10, 13)).toEqual([3, 4, 5]); // the cap starts again in block 2
  });

  it('relaxes only when nothing has room, and never caps an unknown topic', () => {
    const news = Array.from({ length: 6 }, (_, i) => r(i, 'news'));
    expect(capPerBlock(news, 5)).toEqual([0, 1, 2, 3, 4]);
    const unknown = Array.from({ length: 5 }, (_, i) => r(i, null));
    expect(capPerBlock([...unknown, r(9, 'news')], 6)).toEqual([0, 1, 2, 3, 4, 9]);
    expect(capPerBlock([], 10)).toEqual([]);
  });
});
