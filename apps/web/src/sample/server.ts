/**
 * The API, answered in the browser: `pnpm dev:sample` and `pnpm build:sample`. The offline
 * results are the project's real test numbers; stories, readers and traffic are samples.
 *
 * Add ?state=loading, error, slow, empty or healthy to the address to see those states.
 */
import type { FeedCard, FeedResponse, Me } from '@winnow/shared';

import type { AdminFeed, AdminOverview, AdminUser, Explanation } from '../lib/api.ts';
import offline from './results.json' with { type: 'json' };
import { EARLIER, STORIES } from './stories.ts';

const KEY = 'winnow:sample';
const PAGE = 20;
const POOL = 4664;

const TOPICS = [
  ['news', 'News'],
  ['sports', 'Sports'],
  ['finance', 'Money and business'],
  ['travel', 'Travel'],
  ['autos', 'Cars'],
  ['foodanddrink', 'Food and drink'],
  ['weather', 'Weather'],
  ['lifestyle', 'Lifestyle'],
  ['health', 'Health'],
  ['entertainment', 'Entertainment'],
  ['tv', 'TV'],
  ['movies', 'Movies'],
  ['music', 'Music'],
  ['video', 'Video'],
  ['kids', 'Kids'],
].map(([id, label]) => ({ id: id!, label: label! }));

interface Saved {
  me: Me | null;
  hidden: number[];
  turn: number;
}

const load = (): Saved => {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return JSON.parse(raw) as Saved;
  } catch {
    // unreadable or blocked storage: start fresh
  }
  return { me: null, hidden: [], turn: 0 };
};
const store = (s: Saved) => {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    // blocked storage: the sample reader lasts until reload
  }
};

const state = load();
const shown: { ids: number[]; explain: Map<string, Explanation> } = { ids: [], explain: new Map() };

/** A repeatable number in [0, 1) from a string. */
function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  h ^= h >>> 15;
  h = Math.imul(h, 2246822519);
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
}

const scenario = () => new URLSearchParams(window.location.search).get('state');
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
const iso = (hoursAgo: number) => new Date(Date.now() - hoursAgo * 3600_000).toISOString();

/** Picks the best remaining story that keeps each topic to three places in a block of ten. */
function pick(pool: number[], block: number[]): number {
  const n = (c: string) => block.filter((i) => STORIES[i - 1]!.category === c).length;
  const at = pool.findIndex((i) => n(STORIES[i - 1]!.category) < 3);
  return pool.splice(Math.max(at, 0), 1)[0]!;
}

/** Slots of each block of 10 that Popular fills from every topic (the real one: 30%). */
const OPEN_SLOTS = [2, 5, 8];

function feed(page: number, mode: 'winnow' | 'baseline'): FeedResponse {
  if (page === 1) {
    shown.ids = [];
    state.turn += 1;
    store(state);
  }
  const topics = new Set(state.me?.topics ?? []);
  const fallback = scenario() === 'slow';
  const personal = mode === 'winnow' && !fallback;
  const score = (i: number) => {
    const s = STORIES[i - 1]!;
    // The first page of a first visit opens on the same lead every time.
    if (personal && i === 1 && state.turn === 1) return 9;
    const luck = hash(`${s.title}${personal ? state.turn : mode}`);
    return luck + (topics.has(s.category) ? (personal ? 0.7 : 0.2) : 0) - s.hours / 90;
  };
  const pool = STORIES.map((_, k) => k + 1)
    .filter((i) => !shown.ids.includes(i) && !state.hidden.includes(i))
    .sort((a, b) => score(b) - score(a));
  const fresh = pool.filter((i) => STORIES[i - 1]!.hours <= 6).slice(-4);
  const picked: number[] = [];
  const trials = new Set<number>();
  while (scenario() !== 'empty' && picked.length < PAGE && pool.length > 0) {
    const block = picked.slice(picked.length - (picked.length % 10));
    const slot = picked.length % 10;
    const trial = personal && (slot === 3 || slot === 8) ? fresh.pop() : undefined;
    if (trial !== undefined && pool.includes(trial)) {
      pool.splice(pool.indexOf(trial), 1);
      trials.add(trial);
      picked.push(trial);
    } else if (mode === 'baseline' && topics.size > 0) {
      // Like the real Popular: 7 of each 10 from the reader's topics, 3 from everything.
      const mine = !OPEN_SLOTS.includes(slot);
      const part = pool.filter((i) => topics.has(STORIES[i - 1]!.category) === mine);
      const id = pick(part.length > 0 ? part : pool, block);
      pool.splice(pool.indexOf(id), 1);
      picked.push(id);
    } else picked.push(pick(pool, block));
  }
  shown.ids.push(...picked);

  const requestId = crypto.randomUUID();
  const jitter = (key: string, base: number) => {
    const typical = page === 1 && state.turn === 1;
    return typical ? base : Math.round(base * (0.88 + 0.3 * hash(key + requestId)) * 10) / 10;
  };
  const timingsMs = {
    state: jitter('a', 1.6),
    user_tower: jitter('b', 2.9),
    candidates: jitter('c', 5.8),
    features: jitter('d', 18.4),
    ranker: jitter('e', 42.3),
    rerank: jitter('f', 6.6),
  };
  const items = picked.map((n, position): FeedCard => {
    const s = STORIES[n - 1]!;
    const explore = trials.has(n);
    const source = explore ? 'explore' : personal ? 'ann' : fallback ? 'fallback' : 'baseline';
    if (personal) {
      shown.explain.set(`${requestId}/${n}`, explain(n, position, picked.length, explore, topics));
    }
    return {
      articleId: n,
      position,
      title: s.title,
      summary: s.summary,
      source: s.source,
      category: s.category,
      publishedAt: iso(s.hours),
      href: `/story/${n}`,
      candidateSource: source,
      explore,
    };
  });
  return {
    requestId,
    mode,
    page,
    fallback,
    modelVersion: 'v1',
    // Popularity is one sorted list, so it takes a fraction of the time.
    timingsMs: personal
      ? {
          ...timingsMs,
          total: Math.round(Object.values(timingsMs).reduce((a, b) => a + b, 0) * 10) / 10,
        }
      : { total: jitter('z', 4.2) },
    items,
  };
}

function explain(
  n: number,
  position: number,
  count: number,
  explore: boolean,
  topics: Set<string>,
): Explanation {
  const s = STORIES[n - 1]!;
  const r = (k: string) => hash(`${s.title}${k}`);
  const first = position === 0;
  const place = position + 1;
  const shift = first ? 0 : [0, 0, 1, -1, 2, -3, 4, 0][Math.floor(r('m') * 8)]!;
  const rank = explore ? 60 + Math.floor(r('x') * 240) : Math.max(1, place + shift);
  const retrieval = first ? 260 : 1 + Math.floor(r('r') ** 2 * 399);
  const trending = !explore && !first && r('t') > 0.82;
  const own = topics.has(s.category) ? s.category : ([...topics][0] ?? 'news');
  const titles = EARLIER[s.category] ?? EARLIER['news']!;
  const other = EARLIER[own]!;
  const near = 0.52 + 0.3 * r('s');
  const round = (x: number) => Math.round(x * 10_000) / 10_000;
  return {
    funnel: { pool: POOL, candidates: 500, ranked: 500, reranked: 50, shown: count },
    source: explore ? 'explore' : trending ? 'trending' : 'ann',
    retrieval_rank: explore || trending ? null : retrieval,
    retrieval_cosine: explore || trending ? null : first ? 0.26 : round(0.71 - retrieval / 900),
    ranker_rank: rank,
    p_click: first ? 0.42 : explore ? round(0.02 + 0.03 * r('p')) : round(0.39 / (1 + rank * 0.09)),
    position,
    moved_by_rerank: place - rank,
    explore,
    explore_prob: explore ? round(0.08 + 0.3 * r('e')) : null,
    because_you_read: [
      {
        article_id: 9000 + n,
        title: titles[0]!,
        similarity: first ? 0.68 : round(near),
        kind: 'read',
      },
      {
        article_id: 9500 + n,
        title: other[1]!,
        similarity: first ? 0.41 : round(near - 0.08 - 0.15 * r('q')),
        kind: 'topic',
      },
    ],
    category: s.category,
  };
}

const newMe = (topics: string[]): Me => ({
  consentVersion: 'sample',
  topics,
  onboarded: topics.length > 0,
  isDemo: true,
  createdAt: new Date().toISOString(),
});

function overview(): AdminOverview {
  const healthy = scenario() === 'healthy';
  return {
    users: { total: 38, demo: 6, onboarded: 35, active_24h: 9 },
    events24h: { view: 1846, click: 143, not_interested: 21, return: 97 },
    feed: {
      requests_24h: 212,
      fallback_rate: 0.0047,
      recsvc_p50: 74,
      recsvc_p95: 109,
      recsvc_p99: 141,
      api_p50: 92,
      api_p99: 168,
    },
    ingest: {
      feedsEnabled: 178,
      feedsFailing: healthy ? 0 : 3,
      lastFetchOk: iso(0.07),
      articles1h: 86,
      livePool: POOL,
    },
    featurizer: { pending: 0, lag: 0.3 },
    skew: { at: iso(6.2), ok: true, pass_rate: 1, n_values: 48_600 },
    recsvc: { ready: true, model_version: 'v1', catalog: 21_380, index: POOL, redis: true },
  };
}

const PROBLEMS: Array<[string, string, number]> = [
  ['Gangway, travel', 'HTTP 503', 5],
  ['Offbeat, features', 'timed out after 10 s', 2],
  ['Small Print', 'not a valid feed: unclosed <item>', 31],
];
const adminFeeds = (): AdminFeed[] =>
  scenario() === 'healthy'
    ? []
    : PROBLEMS.map(([name, last_error, h], i) => ({
        id: i + 1,
        name,
        enabled: true,
        last_ok_at: iso(h),
        last_error,
        articles_total: 40 + i * 13,
      }));

const demoReaders = new Set([1, 4]);
const adminUsers = (): AdminUser[] =>
  Array.from({ length: 8 }, (_, i) => ({
    id: Math.floor(hash(`reader ${i}`) * 0xffffffff)
      .toString(16)
      .padStart(8, '0'),
    created_at: iso(3 + i * i * 7),
    is_demo: demoReaders.has(i),
    n_topics: 3 + (i % 5),
    n_events: Math.floor(hash(`events ${i}`) * 420) + 6,
  }));

const reply = (status: number, body: unknown) =>
  new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
const refuse = (status: number, code: string, message: string) =>
  reply(status, { error: { code, message } });

export async function sampleFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const url = new URL(input, window.location.origin);
  const body = (typeof init.body === 'string' ? JSON.parse(init.body) : {}) as {
    topics?: string[];
    code?: string;
    isDemo?: boolean;
    events?: Array<{ type: string; articleId: number }>;
  };
  const route = `${init.method ?? 'GET'} ${url.pathname}`;
  const setMe = (me: Me | null, forget = false) => {
    state.me = me;
    if (forget) {
      state.hidden = [];
      state.turn = 0;
    }
    store(state);
    return me;
  };
  await wait(route === 'GET /api/feed' ? 420 : 140);

  switch (route) {
    case 'GET /api/me':
      return state.me ? reply(200, state.me) : refuse(401, 'no_session', 'no session');
    case 'GET /api/topics':
      return reply(200, { topics: TOPICS });
    case 'POST /api/session':
      return reply(201, { created: true, me: setMe(newMe([]), true) });
    case 'POST /api/onboarding':
      return reply(200, { me: setMe(newMe(body.topics ?? [])), seeded: 12, seededOk: true });
    case 'PUT /api/me/topics':
      return reply(200, setMe(newMe(body.topics ?? [])));
    case 'GET /api/feed': {
      if (scenario() === 'loading') await new Promise(() => {});
      if (scenario() === 'error') return refuse(503, 'unavailable', 'The server is not answering.');
      const mode = url.searchParams.get('mode') === 'baseline' ? 'baseline' : 'winnow';
      return reply(200, feed(Number(url.searchParams.get('page') ?? 1), mode));
    }
    case 'POST /api/events':
      for (const e of body.events ?? []) {
        if (e.type === 'not_interested') state.hidden.push(e.articleId);
      }
      store(state);
      return reply(200, { accepted: body.events?.length ?? 0, duplicates: 0 });
    case 'POST /api/device-code':
      return reply(201, {
        code: Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) =>
          'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'.charAt(b % 32),
        ).join(''),
        expiresAt: new Date(Date.now() + 600_000).toISOString(),
      });
    case 'POST /api/device-code/claim':
      return refuse(400, 'invalid_code', 'invalid code');
    case 'POST /api/me/reset':
      return reply(200, setMe(newMe([]), true));
    case 'DELETE /api/me':
      setMe(null, true);
      return reply(204, null);
    case 'GET /api/results':
      return reply(200, {
        offline,
        live: {
          users: 38,
          liveArticles: POOL,
          feedRequests: 1294,
          clicks: 871,
          ctrByMode: {
            winnow: { served: 18_240, clicked: 742, ctr: 742 / 18_240 },
            baseline: { served: 4_160, clicked: 129, ctr: 129 / 4_160 },
          },
        },
      });
    case 'GET /api/admin/overview':
      return reply(200, overview());
    case 'GET /api/admin/feeds':
      return reply(200, { feeds: adminFeeds() });
    case 'GET /api/admin/users':
      return reply(200, { users: adminUsers() });
  }
  const explained = /^GET \/api\/explain\/(.+)$/.exec(route);
  if (explained) {
    const e = shown.explain.get(explained[1]!);
    return e ? reply(200, e) : refuse(404, 'not_found', 'no explanation');
  }
  const demo = /^POST \/api\/admin\/users\/(.+)\/demo$/.exec(route);
  if (demo) {
    const at = adminUsers().findIndex((u) => u.id === demo[1]);
    if (body.isDemo) demoReaders.add(at);
    else demoReaders.delete(at);
    return reply(200, { id: demo[1], isDemo: body.isDemo });
  }
  return refuse(404, 'not_found', route);
}
