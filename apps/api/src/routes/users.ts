/**
 * Session, profile and data controls: consent, onboarding, topics, device codes, "Reset me" and
 * "Delete my data".
 */
import { randomInt } from 'node:crypto';

import {
  DeviceCodeClaim,
  SessionRequest,
  TopicsRequest,
  type Me,
  type Topic,
} from '@winnow/shared';
import { Router } from 'express';

import { transaction, type Deps } from '../deps.js';
import { ApiError, parse } from '../errors.js';
import { ipLimit, tooMany } from '../ratelimit.js';
import {
  clearSession,
  currentUser,
  findUser,
  requireUser,
  setSession,
  userOf,
  type User,
} from '../session.js';
import { keepAnonymousCounts, purgeStreamEntries, wipeUserState } from '../userdata.js';

const CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'; // no 0/O or 1/I
const CODE_TTL_MINUTES = 10;

export const toMe = (u: User): Me => ({
  consentVersion: u.consentVersion,
  topics: u.topics,
  onboarded: u.topics.length > 0,
  isDemo: u.isDemo,
  createdAt: u.createdAt.toISOString(),
});

function checkTopics(topics: string[], known: Topic[]): void {
  const ids = new Set(known.map((t) => t.id));
  const bad = topics.filter((t) => !ids.has(t));
  if (bad.length > 0) throw new ApiError(400, 'unknown_topic', `unknown topics: ${bad.join(', ')}`);
}

async function requestIdsOf(deps: Deps, uid: string): Promise<string[]> {
  const { rows } = await deps.db.query<{ id: string }>(
    `SELECT id FROM feed_requests WHERE user_id = $1 AND at > now() - interval '1 day'`,
    [uid],
  );
  return rows.map((r) => r.id);
}

export function userRoutes(deps: Deps): Router {
  const r = Router();
  const auth = requireUser(deps.db);

  r.get('/topics', (_req, res) => {
    res.json({ topics: deps.topics });
  });

  r.post('/session', async (req, res) => {
    parse(SessionRequest, req.body);
    const existing = await currentUser(req, deps.db);
    if (existing !== null) {
      res.json({ created: false, me: toMe(existing) });
      return;
    }
    const { rows } = await deps.db.query<{ id: string }>(
      `INSERT INTO users (consent_version, consented_at, age_confirmed)
       VALUES ($1, now(), true) RETURNING id`,
      [req.body.consentVersion],
    );
    const id = rows[0]!.id;
    setSession(res, deps.config, id);
    const user = await findUser(deps.db, id);
    res.status(201).json({ created: true, me: toMe(user!) });
  });

  r.get('/me', auth, (_req, res) => {
    res.json(toMe(userOf(res)));
  });

  /** First choice of topics: saves them and seeds a pseudo-history in recsvc. */
  r.post('/onboarding', auth, async (req, res) => {
    const { topics } = parse(TopicsRequest, req.body);
    checkTopics(topics, deps.topics);
    const user = userOf(res);
    await deps.db.query(`UPDATE users SET topics = $2 WHERE id = $1`, [user.id, topics]);
    let seeded: number[] = [];
    let seededOk = true;
    try {
      const out = await deps.recsvc.onboard(user.id, topics);
      seeded = out.seeded;
      if (seeded.length > 0 && out.asOf !== null) {
        // Kept so the skew check can replay this reader's features from the logs.
        await deps.db.query(
          `UPDATE users SET seeded_items = $2, seeded_at = to_timestamp($3) WHERE id = $1`,
          [user.id, seeded, out.asOf],
        );
      }
    } catch (err) {
      // The topics are saved either way; the feed then starts from the baseline's topic mix
      // and personalises as clicks arrive.
      seededOk = false;
      req.log.warn({ err: String(err) }, 'recsvc onboard failed');
    }
    res.json({ me: toMe({ ...user, topics }), seeded: seeded.length, seededOk });
  });

  /** Later topic changes (settings). The baseline's topic mix uses them straight away. */
  r.put('/me/topics', auth, async (req, res) => {
    const { topics } = parse(TopicsRequest, req.body);
    checkTopics(topics, deps.topics);
    const user = userOf(res);
    await deps.db.query(`UPDATE users SET topics = $2 WHERE id = $1`, [user.id, topics]);
    res.json(toMe({ ...user, topics }));
  });

  r.post('/device-code', auth, async (_req, res) => {
    const user = userOf(res);
    const code = Array.from(
      { length: 8 },
      () => CODE_ALPHABET[randomInt(CODE_ALPHABET.length)],
    ).join('');
    await deps.db.query(`DELETE FROM device_codes WHERE user_id = $1 OR expires_at < now()`, [
      user.id,
    ]);
    const { rows } = await deps.db.query<{ expires_at: Date }>(
      `INSERT INTO device_codes (code, user_id, expires_at)
       VALUES ($1, $2, now() + make_interval(mins => $3)) RETURNING expires_at`,
      [code, user.id, CODE_TTL_MINUTES],
    );
    res.status(201).json({ code, expiresAt: rows[0]!.expires_at.toISOString() });
  });

  r.post(
    '/device-code/claim',
    ipLimit(deps.limiter, 'claim', deps.config.claimsPerMinute),
    async (req, res) => {
      const { code } = parse(DeviceCodeClaim, req.body);
      const { rows } = await deps.db.query<{ user_id: string }>(
        `DELETE FROM device_codes WHERE code = $1 AND expires_at > now() RETURNING user_id`,
        [code],
      );
      const uid = rows[0]?.user_id;
      const user = uid === undefined ? null : await findUser(deps.db, uid);
      if (user === null) throw new ApiError(404, 'invalid_code', 'code is wrong or expired');
      setSession(res, deps.config, user.id);
      res.json(toMe(user));
    },
  );

  /**
   * "Reset me": forget the user's history and topics but keep the session, so a demo can show
   * cold start again (pick topics, click a few stories, watch the feed change).
   */
  r.post('/me/reset', auth, async (_req, res) => {
    const user = userOf(res);
    if (!deps.limiter.take(`reset:${user.id}`, 10)) throw tooMany();
    const requestIds = await requestIdsOf(deps, user.id);
    await transaction(deps, async (c) => {
      await keepAnonymousCounts(c, user.id);
      await c.query(`DELETE FROM events WHERE user_id = $1`, [user.id]);
      await c.query(`DELETE FROM feed_requests WHERE user_id = $1`, [user.id]);
      await c.query(
        `UPDATE users SET topics = '{}', seeded_items = NULL, seeded_at = NULL WHERE id = $1`,
        [user.id],
      );
    });
    await purgeStreamEntries(deps.redis, user.id);
    await wipeUserState(deps.redis, user.id, requestIds);
    res.json(toMe({ ...user, topics: [] }));
  });

  /** "Delete my data": every Postgres row and Redis key of the user, then the cookie. */
  r.delete('/me', auth, async (_req, res) => {
    const user = userOf(res);
    const requestIds = await requestIdsOf(deps, user.id);
    // Stream entries first: once the user row is gone, nothing else points at them.
    await purgeStreamEntries(deps.redis, user.id);
    await wipeUserState(deps.redis, user.id, requestIds);
    // ON DELETE CASCADE removes feed requests and items, events and device codes.
    await transaction(deps, async (c) => {
      await keepAnonymousCounts(c, user.id);
      await c.query(`DELETE FROM users WHERE id = $1`, [user.id]);
    });
    clearSession(res, deps.config);
    res.status(204).end();
  });

  return r;
}
