/**
 * Results: the offline test numbers (MIND-large, frozen at offline-freeze-1) and live totals.
 * Every chart has a table view, and lines are labelled at their ends, so no reading depends on
 * colour alone.
 */
import { useQuery } from '@tanstack/react-query';

import { Figure } from '../charts/base.tsx';
import { Bars, Latency, Lines, Tradeoff, type LineSeries } from '../charts/charts.tsx';
import { Banner, Loading, PageHead, Stat } from '../components/ui.tsx';
import { api, type ResultsPayload } from '../lib/api.ts';
import { num, pct } from '../lib/format.ts';

type Offline = ResultsPayload['offline'];
type Got<K extends keyof Offline> = NonNullable<Offline[K]>;

const SHORT: Record<string, string> = {
  random: 'Random',
  'popularity-s': 'Popularity',
  'bpr-mf': 'Matrix fact.',
  'content-cosine': 'Content sim.',
  'popularity-o': 'Popularity, live',
  'winnow-S': 'Winnow',
  'winnow-O': 'Winnow, live',
};
const FULL: Record<string, string> = {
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
    <article>
      <PageHead title="Does it actually recommend better?">
        <p className="lede">
          Yes, offline. The models learned from a week of Microsoft News logs (the MIND dataset) and
          were tested once, after every choice was frozen, on the following day: 376,471 page views
          they had never seen. Error bars are 95% intervals from resampling readers.
        </p>
      </PageHead>
      {q.isPending && <Loading label="Loading results" />}
      {q.isError && <Banner tone="error">Could not load the results. Reload to try again.</Banner>}
      {q.data && <Body data={q.data} />}
    </article>
  );
}

function Body({ data }: { data: ResultsPayload }) {
  const o = data.offline;
  return (
    <div className="article">
      {o['winnow_mind-large_test'] && o['baselines_mind-large_test'] && (
        <Ranking winnow={o['winnow_mind-large_test']} baselines={o['baselines_mind-large_test']} />
      )}
      {o['cold_start_mind-large_test'] && <ColdStart cs={o['cold_start_mind-large_test']} />}
      {o['rerank_mind-large_test_O'] && <Variety rr={o['rerank_mind-large_test_O']} />}
      {o['e2e_mind-large_test_O'] && <Whole e2e={o['e2e_mind-large_test_O']} />}
      {o['ann_mind-large'] && <Ann ann={o['ann_mind-large']} />}
      <Live live={data.live} />
    </div>
  );
}

function Ranking({
  winnow,
  baselines,
}: {
  winnow: Got<'winnow_mind-large_test'>;
  baselines: Got<'baselines_mind-large_test'>;
}) {
  const rows = [
    ...Object.entries(baselines.models).map(([key, m]) => ({ key, ci: m.ci95['ndcg@10'] })),
    { key: 'winnow-S', ci: winnow.settings.S.ci95['ndcg@10'] },
    { key: 'winnow-O', ci: winnow.settings.O.ci95['ndcg@10'] },
  ]
    .flatMap(({ key, ci }) =>
      ci
        ? [
            {
              name: SHORT[key] ?? key,
              full: FULL[key] ?? key,
              value: ci.mean,
              lo: ci.lo,
              hi: ci.hi,
              ours: key.startsWith('winnow'),
            },
          ]
        : [],
    )
    .sort((a, b) => a.value - b.value);
  const best = rows.filter((r) => !r.ours).at(-1);
  const top = rows.at(-1);
  const lift = best && top ? (top.value / best.value - 1) * 100 : 0;
  return (
    <Figure
      title="Ranking quality"
      takeaway={
        <>
          <p>
            Winnow beats the strongest baseline by <strong>{lift.toFixed(0)}%</strong>, far outside
            the error bars.
          </p>
          <p>
            nDCG@10 is higher when the stories people clicked sit near the top. “Live” means the
            model also sees click counts from the last hours.
          </p>
        </>
      }
      table={{
        head: ['Model', 'nDCG@10', '95% interval'],
        rows: [...rows]
          .reverse()
          .map((r) => [r.full, r.value.toFixed(4), `${r.lo.toFixed(4)} to ${r.hi.toFixed(4)}`]),
      }}
    >
      <Bars rows={rows} max={0.5} ticks={[0, 0.1, 0.2, 0.3, 0.4, 0.5]} metric="nDCG@10" />
    </Figure>
  );
}

function ColdStart({ cs }: { cs: Got<'cold_start_mind-large_test'> }) {
  const levels = cs.levels.filter((l) => l !== 'onboarding');
  const of = (key: string) => levels.map((l) => cs.results[key]?.[l]?.['ndcg@10'] ?? null);
  const all: LineSeries[] = [
    { name: 'Winnow', style: 's1', values: of('winnow') },
    { name: 'Content similarity', style: 's2', values: of('content-cosine') },
    { name: 'Popularity', style: 's3', values: of('popularity-s') },
  ];
  const series = all.filter((s) => s.values.some((v) => v !== null));
  const onboard = cs.results['winnow']?.['onboarding']?.['ndcg@10'];
  return (
    <Figure
      title="New readers"
      takeaway={
        <>
          <p>
            With no history at all Winnow already beats popularity, and three clicks get it most of
            the way.
          </p>
          {onboard !== undefined && (
            <p>
              Picking topics at sign-up scores <strong>{onboard.toFixed(3)}</strong>, better than
              starting from zero.
            </p>
          )}
        </>
      }
      table={{
        head: ['Past clicks', ...series.map((s) => s.name)],
        rows: levels.map((l, i) => [l, ...series.map((s) => s.values[i]?.toFixed(4) ?? '–')]),
      }}
    >
      <Lines
        levels={levels}
        series={series}
        domain={[0.29, 0.46]}
        ticks={[0.3, 0.35, 0.4, 0.45]}
        xName="Past clicks"
        yName="nDCG@10 (axis starts at 0.29)"
        reference={
          onboard === undefined
            ? undefined
            : { value: onboard, label: `topics only, ${onboard.toFixed(3)}` }
        }
      />
    </Figure>
  );
}

function Variety({ rr }: { rr: Got<'rerank_mind-large_test_O'> }) {
  const points = Object.entries(rr.lambdas)
    .map(([lam, m]) => ({
      lambda: Number(lam),
      ndcg: m['ndcg@10']!,
      ild: m['ild@10']!,
      chosen: Number(lam) === rr.chosen_lambda,
    }))
    .sort((a, b) => b.lambda - a.lambda);
  const chosen = points.find((d) => d.chosen);
  return (
    <Figure
      title="Variety costs a little accuracy"
      takeaway={
        <>
          <p>
            The dial λ trades one for the other: lower λ, more varied page. The live setting, λ{' '}
            {rr.chosen_lambda}, was chosen on validation data.
          </p>
          {chosen && (
            <p>
              It keeps <strong>{pct(chosen.ndcg / rr.ranker_only['ndcg@10']!, 1)}</strong> of the
              ranker's nDCG@10. The axes are zoomed in, so the drop looks larger than it is.
            </p>
          )}
        </>
      }
      table={{
        head: ['λ', 'nDCG@10', 'Variety (ILD@10)'],
        rows: points.map((d) => [d.lambda, d.ndcg.toFixed(4), d.ild.toFixed(4)]),
      }}
    >
      <Tradeoff points={points} />
    </Figure>
  );
}

function Whole({ e2e }: { e2e: Got<'e2e_mind-large_test_O'> }) {
  const order: Array<[string, string]> = [
    ['retrieval', 'Retrieval only'],
    ['ranker', 'Add the ranker'],
    ['dedupe_only', 'Remove duplicates'],
    ['cap_only', 'Cap each topic'],
    ['reranked', 'Full re-rank'],
  ];
  const rows = order.flatMap(([k, name]) => {
    const s = e2e.stages[k];
    return s ? [{ name, value: s['recall@10'], ours: k === 'reranked' }] : [];
  });
  const lift = e2e.stages['ranker']!['recall@10'] / e2e.stages['retrieval']!['recall@10'];
  return (
    <Figure
      title="The whole pipeline"
      takeaway={
        <>
          <p>
            The hardest test: choose ten stories from the entire day's pool. Recall@10 is the share
            of clicked stories that made those ten.
          </p>
          <p>
            Retrieval finds {pct(e2e['retrieval/recall@500'], 0)} of clicks in its top 500. The
            ranker then lifts recall@10 by <strong>{lift.toFixed(1)}×</strong>, and the variety
            steps give a little back.
          </p>
        </>
      }
      table={{ head: ['Stage', 'Recall@10'], rows: rows.map((d) => [d.name, d.value.toFixed(4)]) }}
    >
      <Bars rows={rows} max={0.045} ticks={[0, 0.01, 0.02, 0.03, 0.04]} metric="Recall@10" />
    </Figure>
  );
}

function Ann({ ann }: { ann: Got<'ann_mind-large'> }) {
  const points = Object.values(ann.pools)
    .map((p) => {
      const at = p.hnsw.sweep.find((s) => s.ef_search === ann.chosen_ef_search) ?? p.hnsw.sweep[0]!;
      return { size: p.size, hnsw: at.p50_ms, exact: p.exact.p50_ms, recall: at['recall@500'] };
    })
    .sort((a, b) => a.size - b.size);
  const last = points.at(-1)!;
  return (
    <Figure
      title="Fast search at scale"
      takeaway={
        <>
          <p>
            Time to find 500 candidates. At a million articles exact search is{' '}
            <strong>{Math.round(last.exact / last.hnsw)}×</strong> slower than the approximate
            index.
          </p>
          <p>
            The speed has a price: at that size the index finds {pct(last.recall, 0)} of the true
            top 500. For one day's pool, about nine thousand articles, exact search is still the
            faster of the two.
          </p>
        </>
      }
      table={{
        head: ['Articles', 'HNSW, ms', 'Exact, ms', 'HNSW recall@500'],
        rows: points.map((r) => [
          num(r.size),
          r.hnsw.toFixed(2),
          r.exact.toFixed(2),
          r.recall.toFixed(3),
        ]),
      }}
    >
      <Latency points={points} />
    </Figure>
  );
}

const MODE_NAMES: Record<string, string> = { winnow: 'For you', baseline: 'Popular' };

function Live({ live }: { live: ResultsPayload['live'] }) {
  const modes = Object.entries(live.ctrByMode);
  return (
    <section className="fig">
      <div className="fig__text">
        <h2 className="section-title">Live, right now</h2>
        <p>
          {import.meta.env.MODE === 'sample'
            ? 'Sample figures. In the live app these are running totals from its own readers.'
            : 'Totals from a handful of readers since launch. They show the system running; they are not a controlled experiment.'}
        </p>
      </div>
      <dl className="stats fig__main">
        <Stat label="Live articles" value={num(live.liveArticles)} />
        <Stat label="Readers" value={num(live.users)} />
        <Stat label="Feed pages served" value={num(live.feedRequests)} />
        <Stat label="Clicks" value={num(live.clicks)} />
        {modes.map(([m, s]) => (
          <Stat
            key={m}
            label={`Click rate, ${MODE_NAMES[m] ?? m}`}
            value={s.ctr === null ? '–' : pct(s.ctr)}
            sub={`of ${num(s.served)} stories shown`}
          />
        ))}
      </dl>
    </section>
  );
}
