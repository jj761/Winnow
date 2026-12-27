/** Admin dashboard. The token stays in this tab's sessionStorage and is sent as a bearer header. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';

import { Button, Notice, PageTitle, Spinner } from '../components/ui.tsx';
import { api, ApiError } from '../lib/api.ts';
import { ago, num, pct } from '../lib/format.ts';

const TOKEN_KEY = 'winnow:admin';

export function Admin() {
  const [token, setToken] = useState(() => sessionStorage.getItem(TOKEN_KEY) ?? '');
  const [draft, setDraft] = useState('');
  if (!token) {
    return (
      <div className="space-y-4">
        <PageTitle kicker="Admin">Sign in</PageTitle>
        <form
          className="flex flex-wrap gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            sessionStorage.setItem(TOKEN_KEY, draft);
            setToken(draft);
          }}
        >
          <label htmlFor="admin-token" className="sr-only">
            Admin token
          </label>
          <input
            id="admin-token"
            type="password"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Admin token"
            className="min-h-11 flex-1 rounded-full border border-line bg-card px-4"
          />
          <Button type="submit" disabled={draft.length < 8}>
            Open
          </Button>
        </form>
      </div>
    );
  }
  const signOut = () => {
    sessionStorage.removeItem(TOKEN_KEY);
    setToken('');
  };
  return <Dashboard token={token} onSignOut={signOut} />;
}

function Dashboard({ token, onSignOut }: { token: string; onSignOut: () => void }) {
  const qc = useQueryClient();
  const overview = useQuery({
    queryKey: ['admin', 'overview'],
    queryFn: () => api.admin.overview(token),
    refetchInterval: 15_000,
    retry: false,
  });
  const users = useQuery({
    queryKey: ['admin', 'users'],
    queryFn: () => api.admin.users(token),
    retry: false,
  });
  const feeds = useQuery({
    queryKey: ['admin', 'feeds'],
    queryFn: () => api.admin.feeds(token),
    retry: false,
  });
  const demo = useMutation({
    mutationFn: ({ id, isDemo }: { id: string; isDemo: boolean }) =>
      api.admin.setDemo(token, id, isDemo),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['admin', 'users'] }),
  });

  if (overview.error instanceof ApiError && overview.error.status === 401) {
    return (
      <div className="space-y-3">
        <Notice tone="warn">That token was not accepted.</Notice>
        <Button variant="secondary" onClick={onSignOut}>
          Try another token
        </Button>
      </div>
    );
  }
  const o = overview.data;
  const ms = (v: number | null | undefined) => (v == null ? '–' : `${v.toFixed(0)} ms`);
  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <PageTitle kicker="Admin">System status</PageTitle>
        <Button variant="ghost" onClick={onSignOut}>
          Sign out
        </Button>
      </div>
      {overview.isPending && <Spinner />}
      {o && (
        <>
          <Group title="Traffic (24 h)">
            <Tile
              k="Readers"
              v={num(o.users['total'] ?? 0)}
              sub={`${o.users['active_24h'] ?? 0} active · ${o.users['demo'] ?? 0} demo`}
            />
            <Tile
              k="Feed pages"
              v={num(o.feed['requests_24h'] ?? 0)}
              sub={`fallback ${o.feed['fallback_rate'] == null ? '–' : pct(o.feed['fallback_rate'])}`}
            />
            <Tile k="Views" v={num(o.events24h['view'] ?? 0)} />
            <Tile
              k="Clicks"
              v={num(o.events24h['click'] ?? 0)}
              sub={`${o.events24h['not_interested'] ?? 0} hidden`}
            />
          </Group>
          <Group title="Latency (24 h)">
            <Tile k="recsvc p50" v={ms(o.feed['recsvc_p50'])} />
            <Tile k="recsvc p95" v={ms(o.feed['recsvc_p95'])} />
            <Tile k="recsvc p99" v={ms(o.feed['recsvc_p99'])} />
            <Tile k="API p99" v={ms(o.feed['api_p99'])} sub={`p50 ${ms(o.feed['api_p50'])}`} />
          </Group>
          <Group title="Pipeline">
            <Tile
              k="Live pool"
              v={num(o.ingest.livePool ?? 0)}
              sub={`${o.ingest.articles1h ?? 0} new in the last hour`}
            />
            <Tile
              k="Feeds"
              v={`${o.ingest.feedsEnabled ?? 0}`}
              sub={`${o.ingest.feedsFailing ?? 0} failing · last OK ${ago(o.ingest.lastFetchOk)}`}
            />
            <Tile
              k="Featurizer"
              v={o.featurizer ? `${o.featurizer.pending} pending` : 'no group'}
              sub={o.featurizer?.lag != null ? `lag ${o.featurizer.lag}` : undefined}
            />
            <Tile
              k="Model"
              v={String(o.recsvc?.['model_version'] ?? 'offline')}
              sub={
                o.recsvc ? `${num(Number(o.recsvc['index'] ?? 0))} indexed` : 'recsvc unreachable'
              }
            />
          </Group>
          <p className="text-sm text-muted">
            Skew check:{' '}
            {o.skew ? `${o.skew.ok ? 'passed' : 'FAILED'} ${ago(o.skew.at)}` : 'not run yet'}
          </p>
        </>
      )}

      <section className="rounded-3xl border border-line bg-card p-5">
        <h2 className="mb-3 font-serif text-xl">Recent readers</h2>
        {users.data && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-xs text-muted">
                <tr>
                  <th className="py-1 pr-3 font-medium">Reader</th>
                  <th className="py-1 pr-3 font-medium">Joined</th>
                  <th className="py-1 pr-3 font-medium">Events</th>
                  <th className="py-1 font-medium">Demo</th>
                </tr>
              </thead>
              <tbody>
                {users.data.users.map((u) => (
                  <tr key={u.id} className="border-t border-line">
                    <td className="py-2 pr-3 font-mono text-xs">{u.id.slice(0, 8)}</td>
                    <td className="py-2 pr-3">{ago(u.created_at)}</td>
                    <td className="py-2 pr-3">{num(u.n_events)}</td>
                    <td className="py-2">
                      <input
                        type="checkbox"
                        aria-label={`Demo reader ${u.id.slice(0, 8)}`}
                        checked={u.is_demo}
                        onChange={(e) => demo.mutate({ id: u.id, isDemo: e.target.checked })}
                        className="size-5 accent-accent"
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="rounded-3xl border border-line bg-card p-5">
        <h2 className="mb-3 font-serif text-xl">Feeds with problems</h2>
        {feeds.data &&
          (feeds.data.feeds.some((f) => f.last_error) ? (
            <ul className="space-y-2 text-sm">
              {feeds.data.feeds
                .filter((f) => f.last_error)
                .map((f) => (
                  <li key={f.id} className="flex justify-between gap-3 border-t border-line pt-2">
                    <span>{f.name}</span>
                    <span className="truncate text-right font-mono text-xs text-warn">
                      {f.last_error}
                    </span>
                  </li>
                ))}
            </ul>
          ) : (
            <p className="text-sm text-muted">Every feed is healthy.</p>
          ))}
      </section>
    </div>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="mb-2 text-xs font-medium tracking-wider text-muted uppercase">{title}</h2>
      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">{children}</dl>
    </section>
  );
}

function Tile({ k, v, sub }: { k: string; v: string; sub?: string | undefined }) {
  return (
    <div className="rounded-2xl border border-line bg-card p-4">
      <dt className="text-xs text-muted">{k}</dt>
      <dd className="mt-1 font-serif text-2xl">{v}</dd>
      {sub && <dd className="mt-0.5 text-xs text-muted">{sub}</dd>}
    </div>
  );
}
