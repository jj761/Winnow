/**
 * GET /api/feed: one page of recommendations. recsvc is called with a deadline
 * (RECSVC_TIMEOUT_MS); when it misses, the page comes from a cached trending list instead, and
 * the request is stored with fallback = true. Every served page is logged to feed_requests and
 * feed_items, which is what later training and the skew check read.
 */
import { randomUUID } from 'node:crypto';

import { FeedMode, type FeedCard, type FeedResponse } from '@winnow/shared';
import { Router } from 'express';
import { z } from 'zod';

import { transaction, type Deps } from '../deps.js';
import { ApiError, parse } from '../errors.js';
import { tooMany } from '../ratelimit.js';
import type { RecommendResponse } from '../recsvc.js';
import { requireUser, userOf } from '../session.js';
import { SEEN_SECONDS, SHOWN_MAX, SHOWN_TTL_SECONDS, shownKey } from '../userdata.js';

const Query = z.object({
  page: z.coerce.number().int().min(1).max(50).default(1),
  mode: FeedMode.default('winnow'),
});

interface Served {
  articleId: number;
  position: number;
  source: string;
  score: number | null;
  pClick: number | null;
  explore: boolean;
  exploreProb: number | null;
  features: Record<string, number | null> | null;
}

/** The re-ranker's category cap (config/rerank.yaml), applied to the fallback page too. */
export const CAP_PER_BLOCK = 3;
export const CAP_BLOCK = 10;

export interface Ranked {
  id: number;
  category: string | null;
}

/**
 * The first `n` of `ranked` (best first) with at most `cap` of one category in each block of
 * `block` positions: each position takes the best remaining item whose category has room, and
 * only when none has room the best remaining one (the re-ranker's relaxation). Unknown
 * categories are not capped.
 */
export function capPerBlock(
  ranked: Ranked[],
  n: number,
  cap = CAP_PER_BLOCK,
  block = CAP_BLOCK,
): number[] {
  const left = [...ranked];
  const out: number[] = [];
  let counts = new Map<string, number>();
  while (out.length < n && left.length > 0) {
    if (out.length % block === 0) counts = new Map();
    let k = left.findIndex((r) => r.category === null || (counts.get(r.category) ?? 0) < cap);
    if (k < 0) k = 0;
    const [pick] = left.splice(k, 1);
    if (pick === undefined) break;
    out.push(pick.id);
    if (pick.category !== null) counts.set(pick.category, (counts.get(pick.category) ?? 0) + 1);
  }
  return out;
}

/** The most clicked live articles of the last day, newest first among ties; cached 60 s. */
export class TrendingCache {
  private ids: Ranked[] = [];
  private at = 0;

  constructor(
    private readonly deps: Pick<Deps, 'db'>,
    private readonly ttlMs = 60_000,
  ) {}

  async get(): Promise<Ranked[]> {
    if (Date.now() - this.at < this.ttlMs && this.ids.length > 0) return this.ids;
    const { rows } = await this.deps.db.query<{ id: string; category: string | null }>(
      `SELECT a.id, a.category
         FROM articles a
         LEFT JOIN (
           SELECT article_id, count(*) AS clicks FROM events
            WHERE type = 'click' AND at > now() - interval '24 hours'
            GROUP BY article_id
         ) c ON c.article_id = a.id
        WHERE a.dup_of IS NULL AND a.expires_at > now()
        ORDER BY coalesce(c.clicks, 0) DESC, a.first_ingested_at DESC
        LIMIT 500`,
    );
    this.ids = rows.map((r) => ({ id: Number(r.id), category: r.category }));
    this.at = Date.now();
    return this.ids;
  }

  invalidate(): void {
    this.at = 0;
  }
}

/**
 * The articles recsvc would leave out for this reader: viewed or clicked in the last 24 h
 * (u:{uid}:seen, kept by the featurizer) or marked "not interested" (u:{uid}:hidden). The
 * fallback applies the same filter, so it does not bring back stories the reader already
 * opened. Read only on the fallback path, which is rare.
 */
async function readerFilter(deps: Pick<Deps, 'redis'>, uid: string): Promise<number[]> {
  const since = Date.now() / 1000 - SEEN_SECONDS;
  const [seen, hidden] = await Promise.all([
    deps.redis.zRangeByScore(`u:${uid}:seen`, since, '+inf'),
    deps.redis.sMembers(`u:${uid}:hidden`),
  ]);
  return [...seen, ...hidden].map(Number);
}

function fromRecsvc(res: RecommendResponse): Served[] {
  const names = res.feature_names;
  return res.items.map((it) => ({
    articleId: it.article_id,
    position: it.position,
    source: it.source,
    score: it.score,
    pClick: it.p_click,
    explore: it.explore,
    exploreProb: it.explore_prob,
    features:
      it.features == null
        ? null
        : Object.fromEntries(names.map((n, i) => [n, it.features?.[i] ?? null])),
  }));
}

export function feedRoutes(deps: Deps, trending: TrendingCache): Router {
  const r = Router();

  r.get('/feed', requireUser(deps.db), async (req, res) => {
    const t0 = performance.now();
    const { page, mode } = parse(Query, req.query);
    const user = userOf(res);
    if (user.topics.length === 0) {
      throw new ApiError(409, 'onboarding_required', 'choose topics first');
    }
    if (!deps.limiter.take(`feed:${user.id}`, deps.config.feedPerMinute)) throw tooMany();

    const key = shownKey(user.id);
    let exclude: number[] = [];
    if (page === 1) await deps.redis.del(key);
    else exclude = (await deps.redis.sMembers(key)).map(Number).slice(0, SHOWN_MAX);

    const requestId = randomUUID();
    const n = deps.config.pageSize;
    let served: Served[];
    let modelVersion: string | null = null;
    let timings: Record<string, number> = {};
    let poolSize: number | null = null;
    let nCandidates: number | null = null;
    let asOf: number | null = null;
    let countersAsOf: number | null = null;
    let fallback = false;
    try {
      const out = await deps.recsvc.recommend({
        request_id: requestId,
        user_id: user.id,
        n,
        mode,
        exclude_ids: exclude,
        topics: user.topics,
      });
      served = fromRecsvc(out);
      modelVersion = out.model_version;
      timings = { ...out.timings_ms };
      poolSize = out.pool_size;
      nCandidates = out.n_candidates;
      asOf = out.as_of;
      countersAsOf = out.counters_as_of;
    } catch (err) {
      req.log.warn({ err: String(err) }, 'recsvc failed; serving trending fallback');
      fallback = true;
      const skip = new Set([...exclude, ...(await readerFilter(deps, user.id))]);
      served = capPerBlock(
        (await trending.get()).filter((r) => !skip.has(r.id)),
        n,
      ).map((articleId, position) => ({
        articleId,
        position,
        source: 'fallback',
        score: null,
        pClick: null,
        explore: false,
        exploreProb: null,
        features: null,
      }));
    }

    const cards = await loadCards(deps, served);
    const kept = served.filter((s) => cards.has(s.articleId));
    timings['api_total'] = Math.round((performance.now() - t0) * 1000) / 1000;

    await transaction(deps, async (c) => {
      await c.query(
        `INSERT INTO feed_requests
           (id, user_id, mode, model_version, timings, fallback, pool_size, n_candidates,
            as_of, counters_as_of)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, to_timestamp($9), to_timestamp($10))`,
        [
          requestId,
          user.id,
          mode,
          modelVersion,
          timings,
          fallback,
          poolSize,
          nCandidates,
          asOf,
          countersAsOf,
        ],
      );
      if (kept.length === 0) return;
      const values: unknown[] = [];
      const tuples = kept.map((s, i) => {
        values.push(
          requestId,
          s.position,
          s.articleId,
          s.source,
          s.score,
          s.pClick,
          s.explore,
          s.exploreProb,
          s.features === null ? null : JSON.stringify(s.features),
        );
        const b = i * 9;
        return `($${b + 1}, $${b + 2}, $${b + 3}, $${b + 4}, $${b + 5}, $${b + 6}, $${b + 7}, $${b + 8}, $${b + 9})`;
      });
      await c.query(
        `INSERT INTO feed_items
           (request_id, position, article_id, source, score, p_click, explore, explore_prob, features)
         VALUES ${tuples.join(', ')}`,
        values,
      );
    });

    if (kept.length > 0) {
      await deps.redis
        .multi()
        .sAdd(
          key,
          kept.map((s) => String(s.articleId)),
        )
        .expire(key, SHOWN_TTL_SECONDS)
        .exec();
    }

    const items: FeedCard[] = kept.map((s) => {
      const a = cards.get(s.articleId)!;
      return {
        ...a,
        position: s.position,
        href: `/r/${s.articleId}?req=${requestId}&pos=${s.position}`,
        candidateSource: s.source,
        explore: s.explore,
      };
    });
    const body: FeedResponse = {
      requestId,
      mode,
      page,
      fallback,
      modelVersion,
      timingsMs: timings,
      items,
    };
    res.json(body);
  });

  return r;
}

type Card = Omit<FeedCard, 'position' | 'href' | 'candidateSource' | 'explore'>;

async function loadCards(deps: Deps, served: Served[]): Promise<Map<number, Card>> {
  if (served.length === 0) return new Map();
  const { rows } = await deps.db.query<{
    id: string;
    title: string;
    summary: string;
    category: string | null;
    published_at: Date | null;
    first_ingested_at: Date;
    source: string | null;
  }>(
    `SELECT a.id, a.title, a.summary, a.category, a.published_at, a.first_ingested_at,
            f.name AS source
       FROM articles a LEFT JOIN feeds f ON f.id = a.feed_id
      WHERE a.id = ANY($1::bigint[])`,
    [served.map((s) => s.articleId)],
  );
  return new Map(
    rows.map((r) => [
      Number(r.id),
      {
        articleId: Number(r.id),
        title: r.title,
        summary: r.summary,
        source: r.source,
        category: r.category,
        publishedAt: (r.published_at ?? r.first_ingested_at).toISOString(),
      },
    ]),
  );
}
