/** Client events, the click-logging redirect, and the "Why this?" explanation. */
import { randomUUID } from 'node:crypto';

import { EventBatch } from '@winnow/shared';
import { Router } from 'express';

import type { Deps } from '../deps.js';
import { ApiError, notFound, parse } from '../errors.js';
import { recordEvents } from '../events.js';
import { tooMany } from '../ratelimit.js';
import { RecsvcError } from '../recsvc.js';
import { currentUser, isUuid, requireUser, userOf } from '../session.js';

export function activityRoutes(deps: Deps): Router {
  const api = Router();

  api.post('/events', requireUser(deps.db), async (req, res) => {
    const { events } = parse(EventBatch, req.body);
    const user = userOf(res);
    if (!deps.limiter.take(`events:${user.id}`, deps.config.eventsPerMinute, events.length)) {
      throw tooMany();
    }
    const out = await recordEvents(
      deps,
      user.id,
      events.map((e) => ({
        id: e.id,
        type: e.type,
        articleId: e.articleId,
        requestId: e.requestId ?? null,
        position: e.position ?? null,
        clientAt: e.clientAt ?? null,
        value: e.value ?? null,
      })),
    );
    res.json(out);
  });

  /** Only the user who received a feed may read its explanations. */
  api.get('/explain/:requestId/:articleId', requireUser(deps.db), async (req, res) => {
    const { requestId, articleId } = req.params as { requestId: string; articleId: string };
    const aid = Number(articleId);
    if (!isUuid(requestId) || !Number.isSafeInteger(aid) || aid <= 0) {
      throw notFound('no explanation for this request and article');
    }
    const { rowCount } = await deps.db.query(
      `SELECT 1 FROM feed_requests WHERE id = $1 AND user_id = $2`,
      [requestId, userOf(res).id],
    );
    if (!rowCount) throw notFound('no explanation for this request and article');
    let out: Record<string, unknown> | null;
    try {
      out = await deps.recsvc.explain(requestId, aid);
    } catch (err) {
      if (err instanceof RecsvcError) {
        throw new ApiError(503, 'recsvc_unavailable', 'explanations are unavailable right now');
      }
      throw err;
    }
    if (out === null) throw notFound('no explanation for this request and article');
    res.json(out);
  });

  return api;
}

/**
 * GET /r/:articleId?req=&pos=: logs the click, then redirects to the article. The target URL
 * is always read from the database, never from the request, so this cannot be an open
 * redirect; only http and https targets are followed.
 */
export function redirectRoutes(deps: Deps): Router {
  const r = Router();
  r.get('/r/:articleId', async (req, res) => {
    const aid = Number(req.params['articleId']);
    if (!Number.isSafeInteger(aid) || aid <= 0) throw notFound('no such article');
    const { rows } = await deps.db.query<{ url: string }>(
      `SELECT url FROM articles WHERE id = $1`,
      [aid],
    );
    const url = rows[0]?.url;
    let target: URL;
    try {
      target = new URL(url ?? '');
    } catch {
      throw notFound('no such article');
    }
    if (target.protocol !== 'http:' && target.protocol !== 'https:') {
      throw notFound('no such article');
    }

    const user = await currentUser(req, deps.db);
    if (user !== null && deps.limiter.take(`clicks:${user.id}`, deps.config.eventsPerMinute)) {
      const reqId = req.query['req'];
      const pos = Number(req.query['pos']);
      try {
        await recordEvents(deps, user.id, [
          {
            id: randomUUID(),
            type: 'click',
            articleId: aid,
            requestId: isUuid(reqId) ? reqId : null,
            position: Number.isInteger(pos) && pos >= 0 && pos <= 1000 ? pos : null,
            clientAt: null,
            value: null,
          },
        ]);
      } catch (err) {
        // A logging failure must not stop the reader from reaching the article.
        req.log.error({ err: String(err) }, 'click logging failed');
      }
    }
    res.redirect(302, target.toString());
  });
  return r;
}
