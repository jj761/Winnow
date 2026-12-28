/** Admin dashboard. The token stays in this tab's sessionStorage and is sent as a bearer header. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';

import { Banner, Button, Icon, Loading, Status } from '../components/ui.tsx';
import { api, ApiError, type AdminOverview } from '../lib/api.ts';
import { ago, ms, num, pct } from '../lib/format.ts';

const TOKEN_KEY = 'winnow:admin';
const MIN_TOKEN = 8;

export function Admin() {
  const [token, setToken] = useState(() => sessionStorage.getItem(TOKEN_KEY) ?? '');
  const [refused, setRefused] = useState(false);
  const signOut = (wasRefused = false) => {
    sessionStorage.removeItem(TOKEN_KEY);
    setToken('');
    setRefused(wasRefused);
  };
  if (token) return <Dashboard key={token} token={token} onSignOut={signOut} />;
  return (
    <SignIn
      refused={refused}
      onToken={(t) => {
        sessionStorage.setItem(TOKEN_KEY, t);
        setToken(t);
      }}
    />
  );
}

function SignIn({ refused, onToken }: { refused: boolean; onToken: (t: string) => void }) {
  const [draft, setDraft] = useState('');
  return (
    <div className="signin stack">
      <h1 className="section-title">Operator sign-in</h1>
      <p>
        The token is the one set for the API. It stays in this tab and is gone when you close it.
      </p>
      <form
        className="field-row"
        onSubmit={(e) => {
          e.preventDefault();
          onToken(draft);
        }}
      >
        <div className="field">
          <label htmlFor="admin-token">Admin token</label>
          <input
            id="admin-token"
            type="password"
            autoComplete="off"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            aria-invalid={refused || undefined}
            aria-describedby={refused ? 'token-error' : undefined}
          />
        </div>
        <Button type="submit" disabled={draft.length < MIN_TOKEN}>
          Sign in
        </Button>
      </form>
      {refused && (
        <p id="token-error" className="field__error" role="alert">
          <Icon name="fail" />
          That token was not accepted. Check it and try again.
        </p>
      )}
      {import.meta.env.MODE === 'sample' && (
        <p className="spec__state">Sample copy: any eight characters will open it.</p>
      )}
    </div>
  );
}

function Dashboard({
  token,
  onSignOut,
}: {
  token: string;
  onSignOut: (refused?: boolean) => void;
}) {
  const qc = useQueryClient();
  const overview = useQuery({
    queryKey: ['admin', token, 'overview'],
    queryFn: () => api.admin.overview(token),
    refetchInterval: 15_000,
    retry: false,
  });
  const users = useQuery({
    queryKey: ['admin', token, 'users'],
    queryFn: () => api.admin.users(token),
    retry: false,
  });
  const feeds = useQuery({
    queryKey: ['admin', token, 'feeds'],
    queryFn: () => api.admin.feeds(token),
    retry: false,
  });
  const demo = useMutation({
    mutationFn: ({ id, isDemo }: { id: string; isDemo: boolean }) =>
      api.admin.setDemo(token, id, isDemo),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['admin', token, 'users'] }),
  });

  if (overview.error instanceof ApiError && overview.error.status === 401) {
    return (
      <div className="signin stack">
        <Banner tone="error">That token was not accepted.</Banner>
        <Button variant="quiet" onClick={() => onSignOut(true)}>
          Try another token
        </Button>
      </div>
    );
  }
  const failing = feeds.data?.feeds.filter((f) => f.last_error) ?? [];
  return (
    <div className="console">
      <div className="console__head">
        <h1>Control room</h1>
        <Button variant="quiet" onClick={() => onSignOut()}>
          Sign out
        </Button>
      </div>
      {overview.isPending && <Loading />}
      {overview.isError && (
        <Banner tone="error">
          Could not load the status. {overview.error.message}. Trying again every 15 seconds.
        </Banner>
      )}
      {overview.data && <Overview o={overview.data} />}

      <div className="console__split">
        <section className="panel">
          <h2>Feeds with problems</h2>
          {feeds.isPending && <Loading />}
          {feeds.isError && <Banner tone="error">Could not load the feeds.</Banner>}
          {feeds.data && failing.length === 0 && (
            <p className="panel__empty">
              <Status kind="ok">Every feed is healthy.</Status>
            </p>
          )}
          <ul className="problems">
            {failing.map((f) => (
              <li key={f.id}>
                <Status kind="warn">{f.name}</Status>
                <span className="num">
                  {f.last_error} · last OK {f.last_ok_at ? ago(f.last_ok_at) : 'never'}
                </span>
              </li>
            ))}
          </ul>
        </section>

        <section className="panel">
          <h2>Recent readers</h2>
          {users.isPending && <Loading />}
          {users.isError && <Banner tone="error">Could not load the readers.</Banner>}
          {users.data && (
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Reader</th>
                  <th scope="col">Joined</th>
                  <th scope="col" className="r">
                    Events
                  </th>
                  <th scope="col" className="r">
                    Demo
                  </th>
                </tr>
              </thead>
              <tbody>
                {users.data.users.map((u) => (
                  <tr key={u.id}>
                    <td className="num">{u.id.slice(0, 8)}</td>
                    <td>{ago(u.created_at)}</td>
                    <td className="num r">{num(u.n_events)}</td>
                    <td className="r">
                      <label className="cell-check">
                        <span className="sr-only">Demo reader {u.id.slice(0, 8)}</span>
                        <input
                          type="checkbox"
                          checked={u.is_demo}
                          onChange={(e) => demo.mutate({ id: u.id, isDemo: e.target.checked })}
                        />
                      </label>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>
    </div>
  );
}

function Overview({ o }: { o: AdminOverview }) {
  const r = o.recsvc;
  const failing = o.ingest.feedsFailing ?? 0;
  const fallback = o.feed['fallback_rate'];
  return (
    <>
      <Panel title="System status">
        <Tile k="recsvc">
          <Status kind={r?.ready ? 'ok' : 'fail'}>
            {r ? (r.ready ? 'Ready' : 'Not ready') : 'Unreachable'}
          </Status>
        </Tile>
        <Tile k="Redis">
          <Status kind={r?.redis ? 'ok' : r ? 'fail' : 'warn'}>
            {r ? (r.redis ? 'OK' : 'Down') : 'Unknown'}
          </Status>
        </Tile>
        <Tile k="Model version">{r?.model_version ?? '–'}</Tile>
        <Tile k="Catalog">{r ? num(r.catalog) : '–'}</Tile>
        <Tile k="Index">{r ? num(r.index) : '–'}</Tile>
      </Panel>
      <Panel title="Feed traffic, last 24 h">
        <Tile k="Requests">{num(o.feed['requests_24h'] ?? 0)}</Tile>
        <Tile k="Fallback rate">{fallback == null ? '–' : pct(fallback)}</Tile>
        <Tile k="recsvc p50">{ms(o.feed['recsvc_p50'], 0)}</Tile>
        <Tile k="recsvc p95">{ms(o.feed['recsvc_p95'], 0)}</Tile>
        <Tile k="recsvc p99">{ms(o.feed['recsvc_p99'], 0)}</Tile>
        <Tile k="API p50">{ms(o.feed['api_p50'], 0)}</Tile>
        <Tile k="API p99">{ms(o.feed['api_p99'], 0)}</Tile>
      </Panel>
      <Panel title="Readers and events, last 24 h">
        <Tile k="Readers" sub={`all time, ${o.users['demo'] ?? 0} demo`}>
          {num(o.users['total'] ?? 0)}
        </Tile>
        <Tile k="Active">{num(o.users['active_24h'] ?? 0)}</Tile>
        <Tile k="Views">{num(o.events24h['view'] ?? 0)}</Tile>
        <Tile k="Clicks">{num(o.events24h['click'] ?? 0)}</Tile>
        <Tile k="Not interested">{num(o.events24h['not_interested'] ?? 0)}</Tile>
      </Panel>
      <Panel title="Ingest">
        <Tile k="Feeds enabled">{num(o.ingest.feedsEnabled ?? 0)}</Tile>
        <Tile k="Feeds failing">
          <Status kind={failing > 0 ? 'warn' : 'ok'}>
            {failing > 0 ? `${failing} failing` : 'None'}
          </Status>
        </Tile>
        <Tile k="Last fetch">{o.ingest.lastFetchOk ? ago(o.ingest.lastFetchOk) : '–'}</Tile>
        <Tile k="Articles, last hour">{num(o.ingest.articles1h ?? 0)}</Tile>
        <Tile k="Live pool">{num(o.ingest.livePool ?? 0)}</Tile>
      </Panel>
      <Panel title="Features">
        <Tile k="Featurizer lag" sub={o.featurizer ? `${o.featurizer.pending} pending` : undefined}>
          {o.featurizer?.lag == null ? '–' : `${o.featurizer.lag.toFixed(1)} s`}
        </Tile>
        <Tile k="Last skew check" sub={o.skew ? ago(o.skew.at) : undefined}>
          {o.skew ? (
            <Status kind={o.skew.ok ? 'ok' : 'fail'}>{o.skew.ok ? 'PASS' : 'FAIL'}</Status>
          ) : (
            'Not run'
          )}
        </Tile>
        <Tile k="Pass rate">{o.skew?.pass_rate == null ? '–' : pct(o.skew.pass_rate, 2)}</Tile>
        <Tile k="Values compared">{o.skew ? num(Number(o.skew.n_values)) : '–'}</Tile>
      </Panel>
    </>
  );
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="panel">
      <h2>{title}</h2>
      <dl className="tiles">{children}</dl>
    </section>
  );
}

function Tile({ k, sub, children }: { k: string; sub?: string | undefined; children: ReactNode }) {
  return (
    <div className="tile">
      <dt>{k}</dt>
      <dd className="tile__v">{children}</dd>
      {sub && <dd className="tile__sub">{sub}</dd>}
    </div>
  );
}
