/** The API against the test Postgres, the test Redis and a fake recsvc. */
import { randomUUID } from 'node:crypto';

import { CONSENT_VERSION, EVENT_SCHEMA_VERSION } from '@winnow/shared';
import type { Express } from 'express';
import request from 'supertest';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';

import { createApp } from '../src/app.js';
import { STREAM } from '../src/userdata.js';
import { ADMIN, makeTestEnv, seedArticles, servicesUp, type TestEnv } from './harness.js';

const TOPICS = ['news', 'sports', 'finance'];

describe.skipIf(!servicesUp)('API', () => {
  let env: TestEnv;
  let app: Express;
  let articles: number[];

  beforeAll(async () => {
    env = await makeTestEnv();
    app = createApp(env.deps);
    articles = await seedArticles(env.deps.db, 30);
  });

  afterAll(async () => {
    await env?.close();
  });

  beforeEach(() => {
    env.recsvc.reset();
    env.recsvc.articles = articles;
  });

  /** A browser with a fresh consented session; returns the agent and the user's id. */
  async function newUser(onboard = true) {
    const agent = request.agent(app);
    const res = await agent
      .post('/api/session')
      .send({ consentVersion: CONSENT_VERSION, ageConfirmed: true });
    expect(res.status).toBe(201);
    const { rows } = await env.deps.db.query<{ id: string }>(
      'SELECT id FROM users ORDER BY created_at DESC LIMIT 1',
    );
    if (onboard) {
      expect((await agent.post('/api/onboarding').send({ topics: TOPICS })).status).toBe(200);
    }
    return { agent, uid: rows[0]!.id };
  }

  const event = (type: string, articleId: number, extra: Record<string, unknown> = {}) => ({
    id: randomUUID(),
    type,
    articleId,
    ...extra,
  });

  async function streamFor(uid: string) {
    const all = (await env.deps.redis.xRange(STREAM, '-', '+')) ?? [];
    return all.filter((e) => e.message['user_id'] === uid).map((e) => e.message);
  }

  // ---------------------------------------------------------------- health, errors
  it('reports health of the database, Redis and recsvc', async () => {
    const res = await request(app).get('/api/health');
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({ status: 'ok', db: true, redis: true, recsvc: true });
  });

  it('answers unknown routes and bad JSON with the error shape', async () => {
    const missing = await request(app).get('/api/nope');
    expect(missing.status).toBe(404);
    expect(missing.body.error.code).toBe('not_found');
    const bad = await request(app)
      .post('/api/session')
      .set('content-type', 'application/json')
      .send('{"oops');
    expect(bad.status).toBe(400);
    expect(bad.body.error.code).toBe('bad_request');
  });

  it('refuses bodies over 100 KB', async () => {
    const res = await request(app)
      .post('/api/session')
      .send({ consentVersion: 'x'.repeat(120_000), ageConfirmed: true });
    expect(res.status).toBe(413);
  });

  it('lists the onboarding topics', async () => {
    const res = await request(app).get('/api/topics');
    expect(res.status).toBe(200);
    expect(res.body.topics.map((t: { id: string }) => t.id)).toEqual(
      expect.arrayContaining(TOPICS),
    );
  });

  // ---------------------------------------------------------------- session and consent
  describe('session and consent', () => {
    it('requires a session for personal routes', async () => {
      for (const [method, path] of [
        ['get', '/api/me'],
        ['get', '/api/feed'],
        ['post', '/api/events'],
        ['post', '/api/onboarding'],
        ['delete', '/api/me'],
      ] as const) {
        const res = await request(app)[method](path).send({});
        expect(res.status, `${method} ${path}`).toBe(401);
        expect(res.body.error.code).toBe('no_session');
      }
    });

    it('creates a user only with the current consent version and the 18+ confirmation', async () => {
      const wrong = await request(app)
        .post('/api/session')
        .send({ consentVersion: 'old', ageConfirmed: true });
      expect(wrong.status).toBe(400);
      const noAge = await request(app)
        .post('/api/session')
        .send({ consentVersion: CONSENT_VERSION, ageConfirmed: false });
      expect(noAge.status).toBe(400);
      const { rows } = await env.deps.db.query('SELECT count(*)::int AS n FROM users');
      const before = rows[0].n as number;

      const agent = request.agent(app);
      const ok = await agent
        .post('/api/session')
        .send({ consentVersion: CONSENT_VERSION, ageConfirmed: true });
      expect(ok.status).toBe(201);
      const cookie = String(ok.headers['set-cookie']);
      expect(cookie).toMatch(/winnow_sid=[0-9a-f-]{36}/);
      expect(cookie).toMatch(/HttpOnly/);
      expect(cookie).toMatch(/SameSite=Lax/);
      expect(ok.body.me).toMatchObject({ consentVersion: CONSENT_VERSION, onboarded: false });

      const again = await agent
        .post('/api/session')
        .send({ consentVersion: CONSENT_VERSION, ageConfirmed: true });
      expect(again.status).toBe(200);
      expect(again.body.created).toBe(false);
      const after = await env.deps.db.query('SELECT count(*)::int AS n FROM users');
      expect(after.rows[0].n).toBe(before + 1);
    });

    it('ignores a forged or malformed cookie', async () => {
      const forged = await request(app).get('/api/me').set('cookie', `winnow_sid=${randomUUID()}`);
      expect(forged.status).toBe(401);
      const junk = await request(app).get('/api/me').set('cookie', "winnow_sid=' OR 1=1 --");
      expect(junk.status).toBe(401);
    });
  });

  // ---------------------------------------------------------------- onboarding
  describe('onboarding', () => {
    it('needs at least 3 known, distinct topics', async () => {
      const { agent } = await newUser(false);
      expect((await agent.post('/api/onboarding').send({ topics: ['news'] })).status).toBe(400);
      const dup = await agent.post('/api/onboarding').send({ topics: ['news', 'news', 'tv'] });
      expect(dup.status).toBe(400);
      const unknown = await agent
        .post('/api/onboarding')
        .send({ topics: ['news', 'tv', 'astrology'] });
      expect(unknown.status).toBe(400);
      expect(unknown.body.error.code).toBe('unknown_topic');
    });

    it('saves topics and seeds the pseudo-history in recsvc', async () => {
      const { agent, uid } = await newUser(false);
      const feed = await agent.get('/api/feed');
      expect(feed.status).toBe(409);
      expect(feed.body.error.code).toBe('onboarding_required');

      const res = await agent.post('/api/onboarding').send({ topics: TOPICS });
      expect(res.status).toBe(200);
      expect(res.body).toMatchObject({ seeded: 2, seededOk: true, me: { onboarded: true } });
      expect(env.recsvc.onboardCalls).toEqual([{ user_id: uid, topics: TOPICS }]);
      expect((await agent.get('/api/me')).body.topics).toEqual(TOPICS);
      const seed = await env.deps.db.query(
        `SELECT seeded_items, extract(epoch FROM seeded_at)::float8 AS seeded_at
           FROM users WHERE id = $1`,
        [uid],
      );
      expect(seed.rows[0]).toEqual({ seeded_items: ['1', '2'], seeded_at: 1_800_000_000.25 });
    });

    it('keeps the topics when recsvc cannot seed', async () => {
      env.recsvc.mode = 'error';
      const { agent } = await newUser(false);
      const res = await agent.post('/api/onboarding').send({ topics: TOPICS });
      expect(res.status).toBe(200);
      expect(res.body.seededOk).toBe(false);
      expect((await agent.get('/api/me')).body.onboarded).toBe(true);
    });

    it('changes topics from settings', async () => {
      const { agent } = await newUser();
      const res = await agent.put('/api/me/topics').send({ topics: ['tv', 'music', 'movies'] });
      expect(res.status).toBe(200);
      expect((await agent.get('/api/me')).body.topics).toEqual(['tv', 'music', 'movies']);
    });
  });

  // ---------------------------------------------------------------- feed
  describe('feed', () => {
    it('serves a page from recsvc and logs the request and its items', async () => {
      const { agent, uid } = await newUser();
      const res = await agent.get('/api/feed');
      expect(res.status).toBe(200);
      expect(res.body).toMatchObject({ mode: 'winnow', page: 1, fallback: false });
      expect(res.body.modelVersion).toBe('test');
      expect(res.body.items).toHaveLength(20);
      const first = res.body.items[0];
      expect(first).toMatchObject({
        articleId: articles[0],
        position: 0,
        title: 'Story 0',
        source: 'Test Wire',
        category: 'news',
        candidateSource: 'ann',
        explore: false,
      });
      expect(first.href).toBe(`/r/${articles[0]}?req=${res.body.requestId}&pos=0`);
      expect(res.body.items[3]).toMatchObject({ explore: true, candidateSource: 'explore' });
      expect(res.body.timingsMs).toMatchObject({ total: 12.5, ranker: 8 });
      expect(res.body.timingsMs.api_total).toBeGreaterThan(0);

      const call = env.recsvc.recommendCalls[0]!;
      expect(call).toMatchObject({ user_id: uid, n: 20, mode: 'winnow', topics: TOPICS });
      expect(call['exclude_ids']).toEqual([]);

      const req = await env.deps.db.query(
        `SELECT user_id, mode, model_version, fallback, pool_size, timings,
                extract(epoch FROM as_of)::float8 AS as_of,
                extract(epoch FROM counters_as_of)::float8 AS counters_as_of
           FROM feed_requests WHERE id = $1`,
        [res.body.requestId],
      );
      expect(req.rows[0]).toMatchObject({
        user_id: uid,
        mode: 'winnow',
        model_version: 'test',
        fallback: false,
        pool_size: 30,
        as_of: 1_800_000_100.5, // recsvc's clock, for the skew check
        counters_as_of: 1_800_000_097.25,
      });
      const items = await env.deps.db.query(
        'SELECT position, article_id, source, explore, features FROM feed_items WHERE request_id = $1 ORDER BY position',
        [res.body.requestId],
      );
      expect(items.rows).toHaveLength(20);
      expect(items.rows[0].features).toEqual({ f1: 1.5, f2: null });
      expect(items.rows[1].features).toBeNull();
    });

    it('excludes what this session already showed on later pages, and resets on page 1', async () => {
      const { agent } = await newUser();
      const p1 = await agent.get('/api/feed?page=1');
      const p2 = await agent.get('/api/feed?page=2');
      expect(p2.status).toBe(200);
      const shown = p1.body.items.map((i: { articleId: number }) => i.articleId);
      expect([...(env.recsvc.recommendCalls[1]!['exclude_ids'] as number[])].sort()).toEqual(
        [...shown].sort(),
      );
      expect(p2.body.items).toHaveLength(10);
      await agent.get('/api/feed?page=1');
      expect(env.recsvc.recommendCalls[2]!['exclude_ids']).toEqual([]);
    });

    it('passes the baseline mode through and rejects unknown modes', async () => {
      const { agent } = await newUser();
      const res = await agent.get('/api/feed?mode=baseline');
      expect(res.status).toBe(200);
      expect(res.body.mode).toBe('baseline');
      expect(env.recsvc.recommendCalls[0]!['mode']).toBe('baseline');
      expect((await agent.get('/api/feed?mode=interleave')).status).toBe(400);
    });

    it.each(['slow', 'error'] as const)(
      'falls back to trending when recsvc is %s',
      async (mode) => {
        const { agent } = await newUser();
        env.recsvc.mode = mode;
        const t0 = Date.now();
        const res = await agent.get('/api/feed');
        expect(res.status).toBe(200);
        expect(Date.now() - t0).toBeLessThan(380); // the 150 ms deadline, not the 400 ms reply
        expect(res.body.fallback).toBe(true);
        expect(res.body.modelVersion).toBeNull();
        expect(res.body.items).toHaveLength(20);
        expect(
          res.body.items.every(
            (i: { candidateSource: string }) => i.candidateSource === 'fallback',
          ),
        ).toBe(true);
        const row = await env.deps.db.query('SELECT fallback FROM feed_requests WHERE id = $1', [
          res.body.requestId,
        ]);
        expect(row.rows[0].fallback).toBe(true);
      },
    );

    it('leaves stories the reader viewed or hid out of the fallback', async () => {
      const { agent, uid: userId } = await newUser();
      env.recsvc.mode = 'error';
      const ids = (await agent.get('/api/feed')).body.items.map(
        (i: { articleId: number }) => i.articleId,
      ) as number[];
      expect(ids.length).toBeGreaterThan(3);
      const now = Date.now() / 1000;
      await env.deps.redis.zAdd(`u:${userId}:seen`, [
        { score: now - 60, value: String(ids[0]) },
        { score: now - 2 * 86400, value: String(ids[2]) }, // older than 24 h: allowed again
      ]);
      await env.deps.redis.sAdd(`u:${userId}:hidden`, String(ids[1]));
      const res = await agent.get('/api/feed');
      expect(res.body.fallback).toBe(true);
      const got = res.body.items.map((i: { articleId: number }) => i.articleId) as number[];
      expect(got).not.toContain(ids[0]);
      expect(got).not.toContain(ids[1]);
      expect(got).toContain(ids[2]);
    });

    it('drops items recsvc returns that are not in the database', async () => {
      const { agent } = await newUser();
      env.recsvc.articles = [articles[0]!, 999_999_999, articles[1]!];
      const res = await agent.get('/api/feed');
      expect(res.body.items.map((i: { articleId: number }) => i.articleId)).toEqual([
        articles[0],
        articles[1],
      ]);
    });
  });

  // ---------------------------------------------------------------- events
  describe('events', () => {
    it('validates the batch', async () => {
      const { agent } = await newUser();
      const post = (events: unknown[], v = EVENT_SCHEMA_VERSION) =>
        agent.post('/api/events').send({ v, events });
      expect((await post([event('click', articles[0]!)])).status).toBe(400); // clients cannot send clicks
      expect((await post([event('return', articles[0]!)])).status).toBe(400); // return needs value
      expect((await post([{ ...event('view', articles[0]!), id: 'not-a-uuid' }])).status).toBe(400);
      expect((await post([event('view', articles[0]!)], 'v0' as never)).status).toBe(400);
      expect((await post([])).status).toBe(400);
      const many = Array.from({ length: 101 }, () => event('view', articles[0]!));
      expect((await post(many)).status).toBe(400);
    });

    it('stores events once and streams them to the featurizer', async () => {
      const { agent, uid } = await newUser();
      const batch = {
        v: EVENT_SCHEMA_VERSION,
        events: [
          event('view', articles[0]!, { requestId: randomUUID(), position: 0 }),
          event('not_interested', articles[1]!),
          event('return', articles[2]!, { value: 42 }),
        ],
      };
      const first = await agent.post('/api/events').send(batch);
      expect(first.status).toBe(200);
      expect(first.body).toEqual({ accepted: 3, duplicates: 0 });
      const rows = await env.deps.db.query(
        'SELECT type, article_id, value FROM events WHERE user_id = $1 ORDER BY type',
        [uid],
      );
      expect(rows.rows.map((r) => r.type)).toEqual(['not_interested', 'return', 'view']);
      let stream = await streamFor(uid);
      expect(stream).toHaveLength(3);
      expect(stream[0]).toMatchObject({ type: 'view', article_id: String(articles[0]) });
      expect(Number(stream[0]!['at'])).toBeGreaterThan(1.7e9);

      // A retry is not stored twice; it is streamed again and the featurizer skips the ids.
      const retry = await agent.post('/api/events').send(batch);
      expect(retry.body).toEqual({ accepted: 0, duplicates: 3 });
      const count = await env.deps.db.query(
        'SELECT count(*)::int AS n FROM events WHERE user_id = $1',
        [uid],
      );
      expect(count.rows[0].n).toBe(3);
      stream = await streamFor(uid);
      expect(stream).toHaveLength(6);
      expect(new Set(stream.map((s) => s['id'])).size).toBe(3);
    });

    it("never streams another user's event under a reused id", async () => {
      const a = await newUser();
      const b = await newUser();
      const ev = event('view', articles[0]!);
      await a.agent.post('/api/events').send({ v: EVENT_SCHEMA_VERSION, events: [ev] });
      const res = await b.agent
        .post('/api/events')
        .send({ v: EVENT_SCHEMA_VERSION, events: [{ ...ev, type: 'not_interested' }] });
      expect(res.body).toEqual({ accepted: 0, duplicates: 1 });
      expect(await streamFor(b.uid)).toHaveLength(0);
    });
  });

  // ---------------------------------------------------------------- redirect
  describe('click redirect', () => {
    it('logs the click and redirects to the stored URL', async () => {
      const { agent, uid } = await newUser();
      const feed = await agent.get('/api/feed');
      const item = feed.body.items[2];
      const res = await agent.get(`${item.href}&url=https://evil.test/`);
      expect(res.status).toBe(302);
      const { rows } = await env.deps.db.query('SELECT url FROM articles WHERE id = $1', [
        item.articleId,
      ]);
      expect(res.headers['location']).toBe(rows[0].url);
      const ev = await env.deps.db.query(
        "SELECT request_id, position, article_id FROM events WHERE user_id = $1 AND type = 'click'",
        [uid],
      );
      expect(ev.rows).toEqual([
        { request_id: feed.body.requestId, position: 2, article_id: String(item.articleId) },
      ]);
      const stream = await streamFor(uid);
      expect(stream.map((s) => s['type'])).toEqual(['click']);
    });

    it('only follows http and https URLs from the database', async () => {
      const bad = await env.deps.db.query<{ id: string }>(
        `INSERT INTO articles (url, url_hash, title, expires_at)
         VALUES ('javascript:alert(1)', 'x', 'Bad', now() + interval '1 day') RETURNING id`,
      );
      expect((await request(app).get(`/r/${bad.rows[0]!.id}`)).status).toBe(404);
      expect((await request(app).get('/r/999999999')).status).toBe(404);
      expect((await request(app).get('/r/abc')).status).toBe(404);
    });

    it('redirects without logging when there is no session', async () => {
      const before = await env.deps.db.query(
        "SELECT count(*)::int AS n FROM events WHERE type = 'click'",
      );
      const res = await request(app).get(`/r/${articles[5]}`);
      expect(res.status).toBe(302);
      const after = await env.deps.db.query(
        "SELECT count(*)::int AS n FROM events WHERE type = 'click'",
      );
      expect(after.rows[0].n).toBe(before.rows[0].n);
    });
  });

  // ---------------------------------------------------------------- explain
  describe('explain', () => {
    it("shows the user's own explanations only", async () => {
      const a = await newUser();
      const b = await newUser();
      const feed = await a.agent.get('/api/feed');
      const rid = feed.body.requestId as string;
      env.recsvc.explanations.set(`${rid}/${articles[0]}`, { source: 'ann', retrieval_rank: 3 });

      const own = await a.agent.get(`/api/explain/${rid}/${articles[0]}`);
      expect(own.status).toBe(200);
      expect(own.body).toEqual({ source: 'ann', retrieval_rank: 3 });
      expect((await b.agent.get(`/api/explain/${rid}/${articles[0]}`)).status).toBe(404);
      expect((await a.agent.get(`/api/explain/${rid}/${articles[1]}`)).status).toBe(404);
      expect((await a.agent.get(`/api/explain/not-a-uuid/1`)).status).toBe(404);

      env.recsvc.mode = 'error';
      expect((await a.agent.get(`/api/explain/${rid}/${articles[0]}`)).status).toBe(503);
    });
  });

  // ---------------------------------------------------------------- device codes
  describe('device codes', () => {
    it('moves the identity to another browser once', async () => {
      const { agent } = await newUser();
      const made = await agent.post('/api/device-code');
      expect(made.status).toBe(201);
      expect(made.body.code).toMatch(/^[A-HJ-NP-Z2-9]{8}$/);

      const phone = request.agent(app);
      const claim = await phone
        .post('/api/device-code/claim')
        .send({ code: made.body.code.toLowerCase() });
      expect(claim.status).toBe(200);
      expect(claim.body.topics).toEqual(TOPICS);
      expect((await phone.get('/api/me')).status).toBe(200);

      const again = await request(app)
        .post('/api/device-code/claim')
        .send({ code: made.body.code });
      expect(again.status).toBe(404);
      expect(again.body.error.code).toBe('invalid_code');
    });

    it('refuses expired codes', async () => {
      const { agent } = await newUser();
      const made = await agent.post('/api/device-code');
      await env.deps.db.query(`UPDATE device_codes SET expires_at = now() - interval '1 second'`);
      const res = await request(app).post('/api/device-code/claim').send({ code: made.body.code });
      expect(res.status).toBe(404);
    });
  });

  // ---------------------------------------------------------------- delete and reset
  describe('delete my data', () => {
    async function plantRedisState(uid: string, requestId: string) {
      const r = env.deps.redis;
      await r.hSet(`u:${uid}:meta`, { n: '3' });
      await r.rPush(`u:${uid}:hist`, ['1', '2']);
      await r.hSet(`u:${uid}:aff`, { '3': '0.5' });
      await r.zAdd(`u:${uid}:seen`, { score: 1, value: '7' });
      await r.sAdd(`u:${uid}:hidden`, '8');
      await r.hSet(`cnt:uc_view:${uid}:3`, { '100': '2' });
      await r.hSet(`cnt:uc_click:${uid}:4`, { '100': '1' });
      await r.zAdd('act:uc_view', { score: 100, value: `${uid}:3` });
      await r.zAdd('act:uc_click', { score: 100, value: `${uid}:4` });
      await r.set(`explain:${requestId}`, '{}');
    }

    it("removes every Postgres row and Redis key of the user, and nobody else's", async () => {
      const me = await newUser();
      const other = await newUser();
      const feed = await me.agent.get('/api/feed');
      await me.agent.get(`${feed.body.items[0].href}`);
      await me.agent
        .post('/api/events')
        .send({ v: EVENT_SCHEMA_VERSION, events: [event('view', articles[0]!)] });
      await me.agent.post('/api/device-code');
      const otherFeed = await other.agent.get('/api/feed');
      await other.agent
        .post('/api/events')
        .send({ v: EVENT_SCHEMA_VERSION, events: [event('view', articles[0]!)] });
      await plantRedisState(me.uid, feed.body.requestId);
      await plantRedisState(other.uid, otherFeed.body.requestId);
      await env.deps.redis.hSet(`cnt:a_view:${articles[0]}`, { '100': '5' }); // aggregate

      const res = await me.agent.delete('/api/me');
      expect(res.status).toBe(204);
      expect(String(res.headers['set-cookie'])).toMatch(/winnow_sid=;/);

      const db = env.deps.db;
      for (const [table, col] of [
        ['users', 'id'],
        ['events', 'user_id'],
        ['feed_requests', 'user_id'],
        ['device_codes', 'user_id'],
      ]) {
        const { rows } = await db.query(
          `SELECT count(*)::int AS n FROM ${table} WHERE ${col} = $1`,
          [me.uid],
        );
        expect(rows[0].n, table).toBe(0);
      }
      const items = await db.query(
        'SELECT count(*)::int AS n FROM feed_items WHERE request_id = $1',
        [feed.body.requestId],
      );
      expect(items.rows[0].n).toBe(0);

      const r = env.deps.redis;
      const leftover = [];
      for await (const batch of r.scanIterator({ MATCH: `*${me.uid}*`, COUNT: 1000 })) {
        leftover.push(...batch);
      }
      expect(leftover).toEqual([]);
      expect(await r.exists(`explain:${feed.body.requestId}`)).toBe(0);
      expect(await r.zScore('act:uc_view', `${me.uid}:3`)).toBeNull();
      expect(await streamFor(me.uid)).toEqual([]);

      // The other user and the aggregate counters are untouched.
      expect(await r.exists(`u:${other.uid}:hist`)).toBe(1);
      expect(await r.zScore('act:uc_view', `${other.uid}:3`)).toBe(100);
      expect(await r.exists(`explain:${otherFeed.body.requestId}`)).toBe(1);
      expect(await r.exists(`cnt:a_view:${articles[0]}`)).toBe(1);
      expect(await streamFor(other.uid)).toHaveLength(1);
      expect((await other.agent.get('/api/me')).status).toBe(200);

      expect((await me.agent.get('/api/me')).status).toBe(401);
    });

    it.each(['delete', 'reset'] as const)(
      '%s keeps the views and clicks as counts per article and time, with no user id',
      async (how) => {
        const db = env.deps.db;
        const { agent, uid } = await newUser();
        const feed = await agent.get('/api/feed');
        await agent.get(feed.body.items[0].href); // a click through the redirect
        await agent.post('/api/events').send({
          v: EVENT_SCHEMA_VERSION,
          events: [
            event('view', articles[0]!),
            event('view', articles[0]!),
            event('view', articles[1]!),
            event('not_interested', articles[2]!),
          ],
        });
        const expected = await db.query<{ article_id: string; type: string; n: number }>(
          `SELECT article_id, type, count(*)::int AS n FROM events
            WHERE user_id = $1 AND type IN ('view', 'click') GROUP BY 1, 2`,
          [uid],
        );
        expect(expected.rows.length).toBeGreaterThanOrEqual(3);
        const total = async () =>
          new Map(
            (
              await db.query<{ k: string; n: number }>(
                `SELECT article_id || ':' || type AS k, sum(n)::int AS n
                   FROM deleted_event_counts GROUP BY 1`,
              )
            ).rows.map((r) => [r.k, r.n]),
          );
        const before = await total();

        if (how === 'delete') expect((await agent.delete('/api/me')).status).toBe(204);
        else expect((await agent.post('/api/me/reset')).status).toBe(200);

        const after = await total();
        for (const e of expected.rows) {
          const k = `${e.article_id}:${e.type}`;
          expect(after.get(k) ?? 0, k).toBe((before.get(k) ?? 0) + e.n);
        }
        const added = [...after.values()].reduce((a, b) => a + b, 0);
        const had = [...before.values()].reduce((a, b) => a + b, 0);
        expect(added - had).toBe(expected.rows.reduce((a, e) => a + e.n, 0)); // no "not interested"
        const cols = await db.query<{ column_name: string }>(
          `SELECT column_name FROM information_schema.columns
            WHERE table_name = 'deleted_event_counts'`,
        );
        expect(cols.rows.map((r) => r.column_name).sort()).toEqual([
          'article_id',
          'at',
          'n',
          'type',
        ]);
      },
    );

    it('"Reset me" forgets history and topics but keeps the session', async () => {
      const { agent, uid } = await newUser();
      const feed = await agent.get('/api/feed');
      await agent.get(feed.body.items[0].href);
      await plantRedisState(uid, feed.body.requestId);

      const res = await agent.post('/api/me/reset');
      expect(res.status).toBe(200);
      expect(res.body).toMatchObject({ onboarded: false, topics: [] });
      const ev = await env.deps.db.query(
        'SELECT count(*)::int AS n FROM events WHERE user_id = $1',
        [uid],
      );
      expect(ev.rows[0].n).toBe(0);
      expect(await env.deps.redis.exists(`u:${uid}:hist`)).toBe(0);
      expect(await streamFor(uid)).toEqual([]);
      expect((await agent.get('/api/me')).status).toBe(200);
      expect((await agent.get('/api/feed')).status).toBe(409);
      const seed = await env.deps.db.query(
        'SELECT seeded_items, seeded_at FROM users WHERE id = $1',
        [uid],
      );
      expect(seed.rows[0]).toEqual({ seeded_items: null, seeded_at: null });
    });
  });

  // ---------------------------------------------------------------- rate limits
  describe('rate limits', () => {
    it('limits feed requests per user', async () => {
      const { agent } = await newUser();
      const limit = env.deps.config.feedPerMinute;
      env.deps.config.feedPerMinute = 3;
      try {
        for (let i = 0; i < 3; i++) expect((await agent.get('/api/feed')).status).toBe(200);
        const res = await agent.get('/api/feed');
        expect(res.status).toBe(429);
        expect(res.body.error.code).toBe('rate_limited');
        const other = await newUser();
        expect((await other.agent.get('/api/feed')).status).toBe(200);
      } finally {
        env.deps.config.feedPerMinute = limit;
      }
    });

    it('counts events, not requests', async () => {
      const { agent } = await newUser();
      const limit = env.deps.config.eventsPerMinute;
      env.deps.config.eventsPerMinute = 5;
      try {
        const batch = (n: number) => ({
          v: EVENT_SCHEMA_VERSION,
          events: Array.from({ length: n }, () => event('view', articles[0]!)),
        });
        expect((await agent.post('/api/events').send(batch(4))).status).toBe(200);
        expect((await agent.post('/api/events').send(batch(2))).status).toBe(429);
        expect((await agent.post('/api/events').send(batch(1))).status).toBe(200);
      } finally {
        env.deps.config.eventsPerMinute = limit;
      }
    });
  });

  // ---------------------------------------------------------------- results and admin
  it('publishes offline results and live aggregates', async () => {
    const res = await request(app).get('/api/results');
    expect(res.status).toBe(200);
    expect(res.body.offline['winnow_mind-large_test']).toMatchObject({ dataset: 'mind-large' });
    expect(res.body.live.users).toBeGreaterThan(0);
    expect(res.body.live.ctrByMode.winnow.served).toBeGreaterThan(0);
    expect(JSON.stringify(res.body.live)).not.toMatch(/[0-9a-f]{8}-[0-9a-f]{4}-/); // no ids
  });

  describe('admin', () => {
    it('needs the admin token', async () => {
      expect((await request(app).get('/api/admin/overview')).status).toBe(401);
      const wrong = await request(app)
        .get('/api/admin/overview')
        .set('authorization', 'Bearer nope');
      expect(wrong.status).toBe(401);
    });

    it('reports the dashboard and flags demo users', async () => {
      const auth = { authorization: `Bearer ${ADMIN}` };
      const res = await request(app).get('/api/admin/overview').set(auth);
      expect(res.status).toBe(200);
      expect(res.body.users.total).toBeGreaterThan(0);
      expect(res.body.feed.requests_24h).toBeGreaterThan(0);
      expect(res.body.feed.fallback_rate).toBeGreaterThan(0);
      expect(res.body.ingest.livePool).toBeGreaterThan(0);
      expect(res.body.recsvc).toMatchObject({ ready: true });

      const { uid, agent } = await newUser();
      const flag = await request(app)
        .post(`/api/admin/users/${uid}/demo`)
        .set(auth)
        .send({ isDemo: true });
      expect(flag.status).toBe(200);
      expect((await agent.get('/api/me')).body.isDemo).toBe(true);
      const list = await request(app).get('/api/admin/users').set(auth);
      expect(list.body.users.find((u: { id: string }) => u.id === uid).is_demo).toBe(true);
      expect((await request(app).get('/api/admin/feeds').set(auth)).body.feeds).toHaveLength(1);
    });
  });
});
