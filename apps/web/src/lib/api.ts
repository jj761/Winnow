/** Typed calls to the Winnow API. Same origin: the dev server proxies /api and /r. */
import {
  CONSENT_VERSION,
  EVENT_SCHEMA_VERSION,
  type ClientEvent,
  type FeedMode,
  type FeedResponse,
  type Me,
  type RecsvcExplanation,
  type RecsvcHealth,
  type Topic,
} from '@winnow/shared';

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

/** `vite --mode sample` answers every call in the browser, from src/sample. */
const send: typeof fetch =
  import.meta.env.MODE === 'sample'
    ? async (input, init) => (await import('../sample/server.ts')).sampleFetch(String(input), init)
    : (input, init) => fetch(input, init);

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body !== undefined) headers.set('content-type', 'application/json');
  const res = await send(path, { ...init, headers, credentials: 'same-origin' });
  if (res.status === 204) return undefined as T;
  const body: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const err = (body as { error?: { code?: string; message?: string } } | null)?.error;
    throw new ApiError(res.status, err?.code ?? 'http_error', err?.message ?? res.statusText);
  }
  return body as T;
}

const post = <T>(path: string, body: unknown = {}) =>
  call<T>(path, { method: 'POST', body: JSON.stringify(body) });

/** recsvc's explanation, passed through by the API (generated from recsvc's contract). */
export type Explanation = RecsvcExplanation;

export interface CI {
  mean: number;
  lo: number;
  hi: number;
}

/** The parts of the offline result files the results page reads. */
export interface ResultsPayload {
  offline: {
    'winnow_mind-large_test': {
      n_impressions: number;
      settings: Record<'S' | 'O', { ci95: Record<string, CI> }>;
    } | null;
    'baselines_mind-large_test': {
      n_users: number;
      models: Record<string, { setting: string; ci95: Record<string, CI> }>;
    } | null;
    'cold_start_mind-large_test': {
      levels: string[];
      population: { users: number };
      results: Record<string, Record<string, Record<string, number>>>;
    } | null;
    'rerank_mind-large_test_O': {
      ranker_only: Record<string, number>;
      lambdas: Record<string, Record<string, number>>;
      chosen_lambda: number;
    } | null;
    'e2e_mind-large_test_O': {
      'retrieval/recall@500': number;
      stages: Record<string, { 'recall@10': number; 'hit@10': number }>;
    } | null;
    'ann_mind-large': {
      chosen_ef_search: number;
      pools: Record<
        string,
        { size: number; hnsw: { sweep: AnnSweep[] }; exact: { p50_ms: number; p99_ms: number } }
      >;
    } | null;
  };
  live: {
    users: number;
    liveArticles: number;
    feedRequests: number;
    clicks: number;
    ctrByMode: Record<string, { served: number; clicked: number; ctr: number | null }>;
  };
}

export interface AnnSweep {
  ef_search: number;
  'recall@500': number;
  p50_ms: number;
  p99_ms: number;
}

export interface AdminOverview {
  users: Record<string, number>;
  events24h: Record<string, number>;
  feed: Record<string, number | null>;
  ingest: {
    feedsEnabled: number | null;
    feedsFailing: number | null;
    lastFetchOk: string | null;
    articles1h: number | null;
    livePool: number | null;
  };
  featurizer: { pending: number; lag: number | null } | null;
  skew: { at: string; ok: boolean; pass_rate: number | null; n_values: number } | null;
  recsvc: RecsvcHealth | null;
}

export interface AdminUser {
  id: string;
  created_at: string;
  is_demo: boolean;
  n_topics: number;
  n_events: number;
}

export interface AdminFeed {
  id: number;
  name: string;
  enabled: boolean;
  last_ok_at: string | null;
  last_error: string | null;
  articles_total: number;
}

const admin = <T>(path: string, token: string, init: RequestInit = {}) =>
  call<T>(`/api/admin${path}`, {
    ...init,
    headers: { ...init.headers, authorization: `Bearer ${token}` },
  });

export const api = {
  me: () => call<Me>('/api/me'),
  topics: () => call<{ topics: Topic[] }>('/api/topics').then((r) => r.topics),
  consent: () =>
    post<{ created: boolean; me: Me }>('/api/session', {
      consentVersion: CONSENT_VERSION,
      ageConfirmed: true,
    }),
  onboard: (topics: string[]) =>
    post<{ me: Me; seeded: number; seededOk: boolean }>('/api/onboarding', { topics }),
  setTopics: (topics: string[]) =>
    call<Me>('/api/me/topics', { method: 'PUT', body: JSON.stringify({ topics }) }),
  feed: (page: number, mode: FeedMode) => call<FeedResponse>(`/api/feed?page=${page}&mode=${mode}`),
  explain: (requestId: string, articleId: number) =>
    call<Explanation>(`/api/explain/${requestId}/${articleId}`),
  sendEvents: (events: ClientEvent[], keepalive = false) =>
    call<{ accepted: number; duplicates: number }>('/api/events', {
      method: 'POST',
      body: JSON.stringify({ v: EVENT_SCHEMA_VERSION, events }),
      keepalive,
    }),
  deviceCode: () => post<{ code: string; expiresAt: string }>('/api/device-code'),
  claimCode: (code: string) => post<Me>('/api/device-code/claim', { code }),
  reset: () => post<Me>('/api/me/reset'),
  deleteMe: () => call<void>('/api/me', { method: 'DELETE' }),
  results: () => call<ResultsPayload>('/api/results'),
  admin: {
    overview: (token: string) => admin<AdminOverview>('/overview', token),
    users: (token: string) => admin<{ users: AdminUser[] }>('/users', token),
    feeds: (token: string) => admin<{ feeds: AdminFeed[] }>('/feeds', token),
    setDemo: (token: string, id: string, isDemo: boolean) =>
      admin<{ id: string; isDemo: boolean }>(`/users/${id}/demo`, token, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ isDemo }),
      }),
  },
};
