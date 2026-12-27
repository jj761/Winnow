/** A small client for recsvc. Every call has a deadline; the caller decides what a miss means. */
import type {
  RecsvcExplanation,
  RecsvcHealth,
  RecsvcOnboardResponse,
  RecsvcRecommendRequest,
  RecsvcRecommendResponse,
} from '@winnow/shared';
import { z } from 'zod';

const Item = z.object({
  article_id: z.number().int(),
  position: z.number().int(),
  source: z.string(),
  score: z.number(),
  p_click: z.number().nullable(),
  explore: z.boolean(),
  explore_prob: z.number().nullable(),
  features: z.array(z.number().nullable()).nullable().exactOptional(),
});

export const RecommendResponse = z.object({
  request_id: z.string(),
  model_version: z.string(),
  as_of: z.number(),
  counters_as_of: z.number().nullable(),
  pool_size: z.number().int(),
  n_candidates: z.number().int(),
  feature_names: z.array(z.string()),
  items: z.array(Item),
  timings_ms: z.record(z.string(), z.number()),
});
export type RecommendResponse = z.infer<typeof RecommendResponse>;

// The runtime schema above and the request below must agree with recsvc's published contract:
// these fail to compile when `pnpm gen:types` brings in a change they do not follow.
type Same<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false;
const responseMatchesContract: Same<RecommendResponse, RecsvcRecommendResponse> = true;
const requestFitsContract: RecommendRequest extends RecsvcRecommendRequest ? true : false = true;
void responseMatchesContract;
void requestFitsContract;

export interface RecommendRequest {
  request_id: string;
  user_id: string;
  n: number;
  mode: 'winnow' | 'baseline';
  exclude_ids: number[];
  topics: string[];
}

export class RecsvcError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

export interface Recsvc {
  recommend(req: RecommendRequest, timeoutMs?: number): Promise<RecommendResponse>;
  /** The pseudo-history recsvc seeded and the time it stamped it with (null: nothing seeded). */
  onboard(userId: string, topics: string[]): Promise<{ seeded: number[]; asOf: number | null }>;
  /** null when recsvc has no explanation (expired, or never stored). */
  explain(requestId: string, articleId: number): Promise<RecsvcExplanation | null>;
  health(): Promise<RecsvcHealth>;
}

export function createRecsvc(baseUrl: string, timeoutMs: number): Recsvc {
  async function call(path: string, init: RequestInit, deadline: number): Promise<Response> {
    let res: Response;
    try {
      res = await fetch(`${baseUrl}${path}`, { ...init, signal: AbortSignal.timeout(deadline) });
    } catch (err) {
      const name = (err as Error).name;
      throw new RecsvcError(
        name === 'TimeoutError' ? `recsvc ${path} timed out after ${deadline} ms` : String(err),
      );
    }
    return res;
  }

  async function postJson(path: string, body: unknown, deadline: number): Promise<unknown> {
    const res = await call(
      path,
      {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      },
      deadline,
    );
    if (!res.ok) throw new RecsvcError(`recsvc ${path} answered ${res.status}`, res.status);
    return res.json();
  }

  return {
    async recommend(req, deadline = timeoutMs) {
      const out = RecommendResponse.safeParse(await postJson('/recommend', req, deadline));
      if (!out.success) throw new RecsvcError('recsvc /recommend returned an unexpected body');
      return out.data;
    },
    async onboard(userId, topics) {
      // Seeding is one-off and not on a feed's critical path, so it gets a longer deadline.
      const body = (await postJson(
        '/onboard',
        { user_id: userId, topics },
        2000,
      )) as Partial<RecsvcOnboardResponse>;
      const seeded = Array.isArray(body.seeded)
        ? body.seeded.filter((x) => typeof x === 'number')
        : [];
      return { seeded, asOf: typeof body.as_of === 'number' ? body.as_of : null };
    },
    async explain(requestId, articleId) {
      const path = `/explain/${encodeURIComponent(requestId)}/${articleId}`;
      const res = await call(path, { method: 'GET' }, 1000);
      if (res.status === 404) return null;
      if (!res.ok) throw new RecsvcError(`recsvc explain answered ${res.status}`, res.status);
      return (await res.json()) as RecsvcExplanation;
    },
    async health() {
      const res = await call('/health', { method: 'GET' }, 1000);
      return (await res.json()) as RecsvcHealth;
    },
  };
}
