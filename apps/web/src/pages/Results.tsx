/**
 * Results: the offline test numbers (MIND-large, frozen at offline-freeze-1) and live totals.
 * Every chart has a table view, and lines are labelled at their ends, so no reading depends on
 * colour alone.
 */
import { useQuery } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  LabelList,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { Notice, PageTitle, Spinner } from '../components/ui.tsx';
import { api, type ResultsPayload } from '../lib/api.ts';
import { num, pct } from '../lib/format.ts';

const AXIS = { stroke: 'var(--viz-axis)', fontSize: 12 };
const TOOLTIP = {
  contentStyle: {
    background: 'var(--color-card)',
    border: '1px solid var(--color-line)',
    borderRadius: 12,
    fontSize: 13,
    color: 'var(--color-ink)',
  },
  cursor: { fill: 'var(--color-line)', opacity: 0.4 },
};

/** Short names for chart axes; the table view uses MODEL_LABELS. */
const SHORT_LABELS: Record<string, string> = {
  random: 'Random',
  'popularity-s': 'Popularity',
  'bpr-mf': 'Matrix fact.',
  'content-cosine': 'Content sim.',
  'popularity-o': 'Popularity, live',
  'winnow-S': 'Winnow',
  'winnow-O': 'Winnow, live',
};

const MODEL_LABELS: Record<string, string> = {
  random: 'Random',
  'popularity-s': 'Popularity (history only)',
  'bpr-mf': 'Matrix factorisation',
  'content-cosine': 'Content similarity',
  'popularity-o': 'Popularity (live counts)',
  'winnow-S': 'Winnow (history only)',
  'winnow-O': 'Winnow (live features)',
};

export function Results() {
  const q = useQuery({ queryKey: ['results'], queryFn: api.results, staleTime: 60_000 });
  return (
    <article className="space-y-8">
      <PageTitle kicker="Results">Does it actually recommend better?</PageTitle>
      <p className="text-[15px] leading-relaxed text-muted">
        Offline numbers come from MIND-large: models trained on a week of Microsoft News logs and
        tested once, after every choice was frozen, on the following day, which they never saw
        (376,471 impressions). Error bars are 95% intervals from resampling users.
      </p>
      {q.isPending && <Spinner label="Loading results" />}
      {q.isError && <Notice tone="warn">Could not load results.</Notice>}
      {q.data && <Body data={q.data} />}
    </article>
  );
}

function Body({ data }: { data: ResultsPayload }) {
  const o = data.offline;
  return (
    <div className="viz space-y-8">
      {o['winnow_mind-large_test'] && o['baselines_mind-large_test'] && (
        <Ranking winnow={o['winnow_mind-large_test']} baselines={o['baselines_mind-large_test']} />
      )}
      {o['cold_start_mind-large_test'] && <ColdStart cs={o['cold_start_mind-large_test']} />}
      {o['rerank_mind-large_test_O'] && <Diversity rr={o['rerank_mind-large_test_O']} />}
      {o['e2e_mind-large_test_O'] && <Pipeline e2e={o['e2e_mind-large_test_O']} />}
      {o['ann_mind-large'] && <Ann ann={o['ann_mind-large']} />}
      <Live live={data.live} />
    </div>
  );
}

function Figure({
  title,
  takeaway,
  children,
  table,
}: {
  title: string;
  takeaway: ReactNode;
  children: ReactNode;
  table: { head: string[]; rows: Array<Array<string | number>> };
}) {
  return (
    <section className="rounded-3xl border border-line bg-card p-5">
      <h2 className="font-serif text-xl">{title}</h2>
      <p className="mt-1 mb-4 text-sm text-muted">{takeaway}</p>
      {children}
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer py-1 text-muted">Show as table</summary>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left">
            <thead className="text-xs text-muted">
              <tr>
                {table.head.map((h) => (
                  <th key={h} className="py-1 pr-4 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="font-mono text-xs">
              {table.rows.map((r) => (
                <tr key={String(r[0])} className="border-t border-line">
                  {r.map((c, i) => (
                    <td key={i} className="py-1.5 pr-4">
                      {c}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

// ------------------------------------------------------------------ ranking quality
function Ranking({
  winnow,
  baselines,
}: {
  winnow: NonNullable<ResultsPayload['offline']['winnow_mind-large_test']>;
  baselines: NonNullable<ResultsPayload['offline']['baselines_mind-large_test']>;
}) {
  const rows = [
    ...Object.entries(baselines.models).map(([k, m]) => ({ key: k, ci: m.ci95['ndcg@10']! })),
    { key: 'winnow-S', ci: winnow.settings.S.ci95['ndcg@10']! },
    { key: 'winnow-O', ci: winnow.settings.O.ci95['ndcg@10']! },
  ]
    .filter((r) => r.ci)
    .sort((a, b) => a.ci.mean - b.ci.mean)
    .map((r) => ({
      name: SHORT_LABELS[r.key] ?? r.key,
      full: MODEL_LABELS[r.key] ?? r.key,
      mean: r.ci.mean,
      err: [r.ci.mean - r.ci.lo, r.ci.hi - r.ci.mean],
      ours: r.key.startsWith('winnow'),
      ci: r.ci,
    }));
  const best = rows.filter((r) => !r.ours).at(-1);
  const top = rows.at(-1);
  const lift = best && top ? (top.mean / best.mean - 1) * 100 : 0;
  return (
    <Figure
      title="Ranking quality"
      takeaway={
        <>
          nDCG@10 rewards putting the stories people clicked near the top (higher is better). Winnow
          beats the strongest baseline by <strong className="text-ink">{lift.toFixed(0)}%</strong>,
          far outside the error bars.
        </>
      }
      table={{
        head: ['Model', 'nDCG@10', '95% interval'],
        rows: [...rows]
          .reverse()
          .map((r) => [r.full, r.mean.toFixed(4), `${r.ci.lo.toFixed(4)} – ${r.ci.hi.toFixed(4)}`]),
      }}
    >
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={rows}
            layout="vertical"
            margin={{ left: 8, right: 48 }}
            barCategoryGap={6}
          >
            <CartesianGrid horizontal={false} stroke="var(--viz-grid)" />
            <XAxis type="number" domain={[0, 0.5]} tick={AXIS} stroke="var(--viz-grid)" />
            <YAxis
              type="category"
              dataKey="name"
              width={104}
              tick={AXIS}
              stroke="var(--viz-grid)"
            />
            <Tooltip {...TOOLTIP} formatter={(v) => Number(v).toFixed(4)} />
            <Bar dataKey="mean" name="nDCG@10" radius={[0, 4, 4, 0]} isAnimationActive>
              {rows.map((r) => (
                <Cell key={r.name} fill={r.ours ? 'var(--series-1)' : 'var(--viz-muted)'} />
              ))}
              <ErrorBar dataKey="err" width={4} stroke="var(--viz-axis)" direction="x" />
              <LabelList
                dataKey="mean"
                position="right"
                formatter={(v) => Number(v).toFixed(3)}
                style={{ fill: 'var(--color-ink)', fontSize: 12 }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Figure>
  );
}

// ------------------------------------------------------------------ cold start
function ColdStart({
  cs,
}: {
  cs: NonNullable<ResultsPayload['offline']['cold_start_mind-large_test']>;
}) {
  const levels = cs.levels.filter((l) => l !== 'onboarding');
  const series = [
    { key: 'winnow', label: 'Winnow', color: 'var(--series-1)' },
    { key: 'content-cosine', label: 'Content similarity', color: 'var(--series-2)' },
    { key: 'popularity-s', label: 'Popularity', color: 'var(--series-3)' },
  ];
  const data = levels.map((l) => ({
    level: l === 'all' ? 'all' : l,
    ...Object.fromEntries(series.map((s) => [s.key, cs.results[s.key]?.[l]?.['ndcg@10'] ?? null])),
  }));
  const onboard = cs.results['winnow']?.['onboarding']?.['ndcg@10'];
  return (
    <Figure
      title="New readers"
      takeaway={
        <>
          Quality by how many past clicks a reader has. With no history at all Winnow already beats
          popularity, and three clicks get it most of the way.
          {onboard !== undefined && <> Picking topics at sign-up scores {onboard.toFixed(3)}.</>}
        </>
      }
      table={{
        head: ['Past clicks', ...series.map((s) => s.label)],
        rows: data.map((d) => [
          d.level,
          ...series.map((s) => {
            const v = (d as Record<string, unknown>)[s.key];
            return typeof v === 'number' ? v.toFixed(4) : '–';
          }),
        ]),
      }}
    >
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ right: 24, top: 8 }}>
            <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
            <XAxis
              dataKey="level"
              tick={AXIS}
              stroke="var(--viz-grid)"
              label={{
                value: 'past clicks',
                position: 'insideBottomRight',
                offset: -2,
                ...AXIS,
                fill: 'var(--viz-axis)',
              }}
            />
            <YAxis domain={[0.28, 0.46]} tick={AXIS} stroke="var(--viz-grid)" width={44} />
            <Tooltip
              {...TOOLTIP}
              cursor={{ stroke: 'var(--viz-axis)' }}
              formatter={(v) => Number(v).toFixed(4)}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {series.map((s) => (
              <Line
                key={s.key}
                type="monotone"
                dataKey={s.key}
                name={s.label}
                stroke={s.color}
                strokeWidth={2}
                dot={{ r: 4, strokeWidth: 2, fill: 'var(--color-card)' }}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Figure>
  );
}

// ------------------------------------------------------------------ diversity
function Diversity({
  rr,
}: {
  rr: NonNullable<ResultsPayload['offline']['rerank_mind-large_test_O']>;
}) {
  const data = Object.entries(rr.lambdas)
    .map(([lam, m]) => ({ lambda: Number(lam), ndcg: m['ndcg@10']!, ild: m['ild@10']! }))
    .sort((a, b) => b.lambda - a.lambda);
  const chosen = data.find((d) => d.lambda === rr.chosen_lambda);
  const base = rr.ranker_only['ndcg@10']!;
  return (
    <Figure
      title="Variety costs a little accuracy"
      takeaway={
        <>
          Lower λ means more variety on the page (higher intra-list diversity). The live setting, λ
          = {rr.chosen_lambda}, was chosen on validation data: it keeps
          {chosen ? ` ${pct(chosen.ndcg / base, 1)}` : ''} of the ranker's nDCG@10.
        </>
      }
      table={{
        head: ['λ', 'nDCG@10', 'Diversity (ILD@10)'],
        rows: data.map((d) => [d.lambda, d.ndcg.toFixed(4), d.ild.toFixed(4)]),
      }}
    >
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ right: 24, top: 16 }}>
            <CartesianGrid stroke="var(--viz-grid)" />
            <XAxis
              dataKey="ild"
              type="number"
              domain={['dataMin - 0.002', 'dataMax + 0.002']}
              tickFormatter={(v: number) => v.toFixed(3)}
              tick={AXIS}
              stroke="var(--viz-grid)"
              label={{
                value: 'diversity →',
                position: 'insideBottomRight',
                offset: -2,
                ...AXIS,
                fill: 'var(--viz-axis)',
              }}
            />
            <YAxis
              dataKey="ndcg"
              domain={['dataMin - 0.002', 'dataMax + 0.002']}
              tickFormatter={(v: number) => v.toFixed(3)}
              tick={AXIS}
              stroke="var(--viz-grid)"
              width={48}
            />
            <Tooltip
              {...TOOLTIP}
              cursor={{ stroke: 'var(--viz-axis)' }}
              labelFormatter={(v) => `diversity ${Number(v).toFixed(4)}`}
              formatter={(v) => Number(v).toFixed(4)}
            />
            <Line
              dataKey="ndcg"
              name="nDCG@10"
              stroke="var(--series-1)"
              strokeWidth={2}
              dot={{ r: 4, strokeWidth: 2, fill: 'var(--color-card)' }}
            >
              <LabelList
                dataKey="lambda"
                position="top"
                formatter={(v) => `λ ${String(v)}`}
                style={{ fill: 'var(--color-muted)', fontSize: 11 }}
              />
            </Line>
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Figure>
  );
}

// ------------------------------------------------------------------ whole pipeline
function Pipeline({
  e2e,
}: {
  e2e: NonNullable<ResultsPayload['offline']['e2e_mind-large_test_O']>;
}) {
  const order: Array<[string, string]> = [
    ['retrieval', 'Retrieval only'],
    ['ranker', '+ ranker'],
    ['dedupe_only', '+ duplicates removed'],
    ['cap_only', '+ topic cap'],
    ['reranked', '+ full re-rank'],
  ];
  const data = order
    .filter(([k]) => e2e.stages[k])
    .map(([k, label]) => ({ name: label, recall: e2e.stages[k]!['recall@10'] }));
  return (
    <Figure
      title="The whole pipeline"
      takeaway={
        <>
          Recall@10 of the full system on the test day: the share of clicked stories that made a top
          10 chosen from the whole day's pool. Retrieval finds {pct(e2e['retrieval/recall@500'], 0)}{' '}
          of clicks in its top 500; the ranker multiplies the top-10 hit rate about four-fold.
        </>
      }
      table={{ head: ['Stage', 'Recall@10'], rows: data.map((d) => [d.name, d.recall.toFixed(4)]) }}
    >
      <div className="h-60">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 20 }}>
            <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
            <XAxis
              dataKey="name"
              tick={{ ...AXIS, fontSize: 11 }}
              stroke="var(--viz-grid)"
              interval={0}
            />
            <YAxis tick={AXIS} stroke="var(--viz-grid)" width={44} />
            <Tooltip {...TOOLTIP} formatter={(v) => Number(v).toFixed(4)} />
            <Bar
              dataKey="recall"
              name="Recall@10"
              fill="var(--series-1)"
              radius={[4, 4, 0, 0]}
              maxBarSize={48}
            >
              <LabelList
                dataKey="recall"
                position="top"
                formatter={(v) => Number(v).toFixed(3)}
                style={{ fill: 'var(--color-ink)', fontSize: 11 }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Figure>
  );
}

// ------------------------------------------------------------------ ANN
function Ann({ ann }: { ann: NonNullable<ResultsPayload['offline']['ann_mind-large']> }) {
  const pools: Array<[string, string, string]> = [
    ['day', 'One day (9k)', 'var(--series-1)'],
    ['all', 'All MIND (104k)', 'var(--series-2)'],
    ['synthetic_1m', 'Synthetic 1M', 'var(--series-3)'],
  ];
  const rows = pools
    .filter(([k]) => ann.pools[k])
    .map(([k, label]) => {
      const p = ann.pools[k]!;
      const at = p.hnsw.sweep.find((s) => s.ef_search === ann.chosen_ef_search) ?? p.hnsw.sweep[0]!;
      return {
        label,
        size: p.size,
        recall: at['recall@500'],
        hnsw: at.p50_ms,
        exact: p.exact.p50_ms,
      };
    });
  return (
    <Figure
      title="Fast search at scale"
      takeaway={
        <>
          Median time to find 500 candidates, approximate index (HNSW, efSearch{' '}
          {ann.chosen_ef_search}) against exact search. The gap grows with the pool: at a million
          items exact search is about{' '}
          {Math.round((rows.at(-1)?.exact ?? 0) / (rows.at(-1)?.hnsw ?? 1))}× slower.
        </>
      }
      table={{
        head: ['Pool', 'Items', 'HNSW p50 ms', 'Exact p50 ms', 'Recall@500'],
        rows: rows.map((r) => [
          r.label,
          num(r.size),
          r.hnsw.toFixed(2),
          r.exact.toFixed(2),
          r.recall.toFixed(3),
        ]),
      }}
    >
      <div className="h-60">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 20 }} barGap={2}>
            <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
            <XAxis dataKey="label" tick={AXIS} stroke="var(--viz-grid)" />
            <YAxis tick={AXIS} stroke="var(--viz-grid)" width={44} unit=" ms" />
            <Tooltip {...TOOLTIP} formatter={(v) => `${Number(v).toFixed(2)} ms`} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Bar
              dataKey="hnsw"
              name="HNSW"
              fill="var(--series-1)"
              radius={[4, 4, 0, 0]}
              maxBarSize={36}
            >
              <LabelList
                dataKey="hnsw"
                position="top"
                formatter={(v) => Number(v).toFixed(1)}
                style={{ fill: 'var(--color-ink)', fontSize: 11 }}
              />
            </Bar>
            <Bar
              dataKey="exact"
              name="Exact"
              fill="var(--series-2)"
              radius={[4, 4, 0, 0]}
              maxBarSize={36}
            >
              <LabelList
                dataKey="exact"
                position="top"
                formatter={(v) => Number(v).toFixed(1)}
                style={{ fill: 'var(--color-ink)', fontSize: 11 }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Figure>
  );
}

// ------------------------------------------------------------------ live
function Live({ live }: { live: ResultsPayload['live'] }) {
  const tiles: Array<[string, string]> = [
    ['Live articles', num(live.liveArticles)],
    ['Readers', num(live.users)],
    ['Feed pages served', num(live.feedRequests)],
    ['Clicks', num(live.clicks)],
  ];
  const modes = Object.entries(live.ctrByMode);
  return (
    <section className="space-y-4">
      <h2 className="font-serif text-xl">Live, right now</h2>
      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {tiles.map(([k, v]) => (
          <div key={k} className="rounded-2xl border border-line bg-card p-4">
            <dt className="text-xs text-muted">{k}</dt>
            <dd className="mt-1 font-serif text-2xl">{v}</dd>
          </div>
        ))}
      </dl>
      {modes.length > 0 && (
        <p className="text-sm text-muted">
          Click rate by mode:{' '}
          {modes
            .map(
              ([m, s]) =>
                `${m === 'winnow' ? 'For you' : 'Popular'} ${s.ctr === null ? '–' : pct(s.ctr)} of ${num(s.served)} shown`,
            )
            .join(' · ')}
          . These are totals from a handful of readers, not a controlled experiment.
        </p>
      )}
    </section>
  );
}
