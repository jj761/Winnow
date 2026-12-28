/** The app's flows against a mocked API: consent, onboarding, feed, explain, settings, results. */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { CONSENT_VERSION, type FeedResponse, type Me } from '@winnow/shared';
import { MemoryRouter } from 'react-router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { AppRoutes } from '../src/App.tsx';
import { events } from '../src/lib/events.ts';

interface Call {
  method: string;
  path: string;
  body: unknown;
}

const TOPICS = [
  { id: 'news', label: 'News' },
  { id: 'sports', label: 'Sports' },
  { id: 'finance', label: 'Money and business' },
  { id: 'tv', label: 'TV' },
];

function meWith(topics: string[]): Me {
  return {
    consentVersion: CONSENT_VERSION,
    topics,
    onboarded: topics.length > 0,
    isDemo: false,
    createdAt: '2026-12-27T10:00:00Z',
  };
}

function feedPage(page: number, overrides: Partial<FeedResponse> = {}): FeedResponse {
  const requestId = `00000000-0000-4000-8000-00000000000${page}`;
  return {
    requestId,
    mode: 'winnow',
    page,
    fallback: false,
    modelVersion: 'v1',
    timingsMs: {
      state: 1,
      user_tower: 2,
      candidates: 3,
      features: 5,
      ranker: 30,
      rerank: 4,
      total: 45,
    },
    items:
      page === 1
        ? [1, 2, 3].map((id, i) => ({
            articleId: id,
            position: i,
            title: `Headline ${id}`,
            summary: `Summary ${id}`,
            source: 'Test Wire',
            category: 'news',
            publishedAt: new Date(Date.now() - 3600_000).toISOString(),
            href: `/r/${id}?req=${requestId}&pos=${i}`,
            candidateSource: i === 1 ? 'explore' : 'ann',
            explore: i === 1,
          }))
        : [],
    ...overrides,
  };
}

/** A tiny fake of the API. `state.me` is null until consent. */
function mockApi(initial: { me: Me | null; feed?: (page: number, mode: string) => FeedResponse }) {
  const state = { me: initial.me };
  const calls: Call[] = [];
  const json = (status: number, body: unknown) =>
    new Response(status === 204 ? null : JSON.stringify(body), {
      status,
      headers: { 'content-type': 'application/json' },
    });
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), 'http://localhost');
    const method = init?.method ?? 'GET';
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ method, path: url.pathname, body });
    const key = `${method} ${url.pathname}`;
    if (key === 'GET /api/me')
      return state.me
        ? json(200, state.me)
        : json(401, { error: { code: 'no_session', message: 'no session' } });
    if (key === 'GET /api/topics') return json(200, { topics: TOPICS });
    if (key === 'POST /api/session') {
      state.me = meWith([]);
      return json(201, { created: true, me: state.me });
    }
    if (key === 'POST /api/onboarding') {
      state.me = meWith((body as { topics: string[] }).topics);
      return json(200, { me: state.me, seeded: 2, seededOk: true });
    }
    if (key === 'PUT /api/me/topics') {
      state.me = meWith((body as { topics: string[] }).topics);
      return json(200, state.me);
    }
    if (key === 'GET /api/feed') {
      const page = Number(url.searchParams.get('page'));
      const mode = url.searchParams.get('mode') ?? 'winnow';
      return json(200, (initial.feed ?? ((p) => feedPage(p)))(page, mode));
    }
    if (key === 'POST /api/events') return json(200, { accepted: 1, duplicates: 0 });
    if (url.pathname.startsWith('/api/explain/')) {
      return json(200, {
        funnel: { pool: 12000, candidates: 480, ranked: 480, reranked: 50, shown: 20 },
        source: 'ann',
        retrieval_rank: 12,
        retrieval_cosine: 0.71,
        ranker_rank: 3,
        p_click: 0.083,
        position: 0,
        moved_by_rerank: 0,
        explore: false,
        explore_prob: null,
        because_you_read: [
          { article_id: 77, title: 'An earlier read', similarity: 0.42, kind: 'read' },
        ],
        category: 'news',
      });
    }
    if (key === 'POST /api/device-code')
      return json(201, {
        code: 'ABCD2345',
        expiresAt: new Date(Date.now() + 600_000).toISOString(),
      });
    if (key === 'POST /api/me/reset') {
      state.me = meWith([]);
      return json(200, state.me);
    }
    if (key === 'DELETE /api/me') {
      state.me = null;
      return json(204, null);
    }
    if (key === 'GET /api/results') return json(200, RESULTS);
    return json(404, { error: { code: 'not_found', message: key } });
  });
  vi.stubGlobal('fetch', fetchMock);
  return { calls, state };
}

function renderAt(path = '/') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe('first visit', () => {
  it('asks for consent, then topics, then shows the feed', async () => {
    const { calls } = mockApi({ me: null });
    const user = userEvent.setup();
    renderAt();

    const agree = await screen.findByRole('button', { name: /i agree/i });
    expect(agree).toBeDisabled();
    expect(calls.some((c) => c.path === '/api/session')).toBe(false);
    await user.click(screen.getByRole('checkbox', { name: /18 or older/i }));
    await user.click(agree);

    expect(
      await screen.findByRole('heading', { name: /what do you like to read/i }),
    ).toBeInTheDocument();
    const show = screen.getByRole('button', { name: /show my feed/i });
    expect(show).toBeDisabled();
    for (const name of ['News', 'Sports', 'TV']) {
      await user.click(screen.getByRole('button', { name }));
    }
    expect(screen.getByRole('button', { name: 'News' })).toHaveAttribute('aria-pressed', 'true');
    await user.click(show);

    expect(await screen.findByRole('link', { name: 'Headline 1' })).toHaveAttribute(
      'href',
      '/r/1?req=00000000-0000-4000-8000-000000000001&pos=0',
    );
    expect(calls.find((c) => c.path === '/api/onboarding')?.body).toEqual({
      topics: ['news', 'sports', 'tv'],
    });
    expect(screen.getByText('New to you')).toBeInTheDocument();
  });
});

describe('feed', () => {
  it('hides a story marked "not interested" and queues the event', async () => {
    mockApi({ me: meWith(['news', 'sports', 'tv']) });
    const user = userEvent.setup();
    const before = events.pending;
    renderAt();
    const card = (await screen.findByRole('link', { name: 'Headline 2' })).closest('article')!;
    await user.click(within(card).getByRole('button', { name: /not interested/i }));
    expect(screen.queryByRole('link', { name: 'Headline 2' })).not.toBeInTheDocument();
    expect(screen.getByText(/you will see fewer stories like this/i)).toBeInTheDocument();
    expect(events.pending).toBe(before + 1);
    await events.flush();
  });

  it('explains a story with the funnel and its stage timings', async () => {
    mockApi({ me: meWith(['news', 'sports', 'tv']) });
    const user = userEvent.setup();
    renderAt();
    const card = (await screen.findByRole('link', { name: 'Headline 1' })).closest('article')!;
    await user.click(within(card).getByRole('button', { name: /why this/i }));
    const dialog = await screen.findByRole('dialog', { name: /why this story/i });
    expect(await within(dialog).findByText('8.3%')).toBeInTheDocument();
    expect(within(dialog).getByText('An earlier read')).toBeInTheDocument();
    expect(within(dialog).getByText(/12,000/)).toBeInTheDocument();
    expect(within(dialog).getByText(/35\.0 ms/)).toBeInTheDocument(); // features + ranker
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('switches to the popularity baseline and remembers it', async () => {
    const { calls } = mockApi({
      me: meWith(['news', 'sports', 'tv']),
      feed: (p, mode) => feedPage(p, { mode: mode as 'winnow' | 'baseline' }),
    });
    const user = userEvent.setup();
    renderAt();
    await screen.findByRole('link', { name: 'Headline 1' });
    await user.click(screen.getByRole('radio', { name: 'Popular' }));
    await waitFor(() =>
      expect(calls.some((c) => c.path === '/api/feed' && c.method === 'GET')).toBe(true),
    );
    await screen.findByText(/the popularity baseline/i);
    expect(localStorage.getItem('winnow:mode')).toBe('baseline');
    // Explanations exist only for the full pipeline.
    expect(screen.queryByRole('button', { name: /why this/i })).not.toBeInTheDocument();
  });

  it('says so when the recommender fell back to popular stories', async () => {
    mockApi({ me: meWith(['news', 'sports', 'tv']), feed: (p) => feedPage(p, { fallback: true }) });
    renderAt();
    expect(await screen.findByText(/the recommender is busy/i)).toBeInTheDocument();
  });

  it('shows an empty state when the pool is empty', async () => {
    mockApi({ me: meWith(['news', 'sports', 'tv']), feed: (p) => feedPage(p, { items: [] }) });
    renderAt();
    expect(await screen.findByText(/no stories yet/i)).toBeInTheDocument();
  });
});

describe('settings', () => {
  it('deletes everything after confirmation and returns to the consent screen', async () => {
    const { calls } = mockApi({ me: meWith(['news', 'sports', 'tv']) });
    localStorage.setItem('winnow:mode', 'baseline'); // the feed choice goes too
    const user = userEvent.setup();
    renderAt('/settings');
    await user.click(await screen.findByRole('button', { name: 'Delete my data' }));
    const dialog = await screen.findByRole('dialog', { name: /delete all your data/i });
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false);
    await user.click(within(dialog).getByRole('button', { name: /delete everything/i }));
    expect(await screen.findByRole('button', { name: /i agree/i })).toBeInTheDocument();
    expect(calls.filter((c) => c.method === 'DELETE' && c.path === '/api/me')).toHaveLength(1);
    expect(localStorage.getItem('winnow:mode')).toBeNull();
  });

  it('resets history and goes back to topic choice', async () => {
    mockApi({ me: meWith(['news', 'sports', 'tv']) });
    const user = userEvent.setup();
    renderAt('/settings');
    await user.click(await screen.findByRole('button', { name: 'Reset me' }));
    await user.click(
      within(await screen.findByRole('dialog')).getByRole('button', { name: 'Reset' }),
    );
    expect(
      await screen.findByRole('heading', { name: /what do you like to read/i }),
    ).toBeInTheDocument();
  });

  it('makes a device code', async () => {
    mockApi({ me: meWith(['news', 'sports', 'tv']) });
    const user = userEvent.setup();
    renderAt('/settings');
    await user.click(await screen.findByRole('button', { name: 'Get a code' }));
    expect(await screen.findByLabelText('Device code')).toHaveTextContent('ABCD2345');
  });

  it('saves changed topics', async () => {
    const { calls } = mockApi({ me: meWith(['news', 'sports', 'tv']) });
    const user = userEvent.setup();
    renderAt('/settings');
    const save = await screen.findByRole('button', { name: 'Save topics' });
    expect(save).toBeDisabled();
    await user.click(await screen.findByRole('button', { name: 'Money and business' }));
    await user.click(save);
    await screen.findByText('Saved.');
    expect(calls.find((c) => c.method === 'PUT')?.body).toEqual({
      topics: ['news', 'sports', 'tv', 'finance'],
    });
  });
});

describe('results', () => {
  it('reports the headline numbers with table views', async () => {
    mockApi({ me: null });
    const user = userEvent.setup();
    renderAt('/results');
    // The page and its chart library are loaded on demand, which is slow on a cold test run.
    expect(
      await screen.findByRole('heading', { name: 'Ranking quality' }, { timeout: 15_000 }),
    ).toBeInTheDocument();
    expect(screen.getByText(/18%/)).toBeInTheDocument(); // 0.476 vs 0.404
    const ranking = screen.getByRole('heading', { name: 'Ranking quality' }).closest('section')!;
    await user.click(within(ranking).getByText('Show as table'));
    expect(within(ranking).getByText('Winnow (live features)')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'New readers' })).toBeInTheDocument();
    expect(screen.getByText('1,234')).toBeInTheDocument();
  }, 20_000); // longer than the 15 s wait above, which the default 5 s test timeout would cut short
});

const ci = (mean: number) => ({ mean, lo: mean - 0.001, hi: mean + 0.001 });
const RESULTS = {
  offline: {
    'winnow_mind-large_test': {
      n_impressions: 376471,
      settings: { S: { ci95: { 'ndcg@10': ci(0.4538) } }, O: { ci95: { 'ndcg@10': ci(0.4763) } } },
    },
    'baselines_mind-large_test': {
      n_users: 255990,
      models: {
        random: { setting: 'S', ci95: { 'ndcg@10': ci(0.2865) } },
        'popularity-o': { setting: 'O', ci95: { 'ndcg@10': ci(0.4041) } },
        'content-cosine': { setting: 'S', ci95: { 'ndcg@10': ci(0.3939) } },
      },
    },
    'cold_start_mind-large_test': {
      levels: ['0', '1', 'all', 'onboarding'],
      population: { users: 39212 },
      results: {
        winnow: {
          '0': { 'ndcg@10': 0.378 },
          '1': { 'ndcg@10': 0.4 },
          all: { 'ndcg@10': 0.448 },
          onboarding: { 'ndcg@10': 0.392 },
        },
        'popularity-s': {
          '0': { 'ndcg@10': 0.307 },
          '1': { 'ndcg@10': 0.307 },
          all: { 'ndcg@10': 0.307 },
        },
      },
    },
    'rerank_mind-large_test_O': null,
    'e2e_mind-large_test_O': null,
    'ann_mind-large': null,
  },
  live: { users: 3, liveArticles: 1234, feedRequests: 10, clicks: 2, ctrByMode: {} },
};
