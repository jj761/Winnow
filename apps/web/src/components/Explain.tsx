/**
 * "Why this?": the request's five stages on one log scale, with this story's rank traced
 * through them, then the story's own numbers and the earlier reads it resembles.
 */
import type { FeedCard } from '@winnow/shared';
import { useQuery } from '@tanstack/react-query';

import { api, ApiError, type Explanation } from '../lib/api.ts';
import { ms, num, pct, sourceLabel } from '../lib/format.ts';
import { Loading, Overlay } from './ui.tsx';

interface Stage {
  key: keyof Explanation['funnel'];
  label: string;
  timing?: string[];
  rank: (e: Explanation) => number | null;
}

const STAGES: Stage[] = [
  { key: 'pool', label: 'Live articles', rank: () => null },
  {
    key: 'candidates',
    label: 'Candidates found',
    timing: ['state', 'user_tower', 'candidates'],
    rank: (e) => e.retrieval_rank,
  },
  {
    key: 'ranked',
    label: 'Scored by the ranker',
    timing: ['features', 'ranker'],
    rank: (e) => e.ranker_rank,
  },
  {
    key: 'reranked',
    label: 'Re-ranked for variety',
    timing: ['rerank'],
    rank: (e) => (e.explore ? null : e.position + 1),
  },
  { key: 'shown', label: 'Shown to you', rank: (e) => e.position + 1 },
];

const ROW = 66;
const BAR_Y = 32;

const spent = (s: Stage, timings: Record<string, number>) =>
  s.timing?.reduce((acc, k) => acc + (timings[k] ?? 0), 0) ?? 0;

interface Dot {
  rank: number;
  x: number;
  y: number;
}

/** Bends only in the gap under a bar, then drops straight through the next row's text line. */
function link(from: Dot | undefined, to: Dot): string {
  if (!from) return `M${to.x} ${to.y}`;
  const turn = to.y - BAR_Y;
  const mid = (from.y + turn) / 2;
  return `C${from.x} ${mid} ${to.x} ${mid} ${to.x} ${turn}L${to.x} ${to.y}`;
}

export function Trace({ e, timings }: { e: Explanation; timings: Record<string, number> }) {
  const top = Math.log10(Math.max(e.funnel.pool, 10));
  const x = (n: number) => Math.min(100, (Math.log10(Math.max(n, 1)) / top) * 100);
  const dots = STAGES.flatMap((s, i) => {
    const rank = s.rank(e);
    return rank === null ? [] : [{ rank, x: x(rank), y: i * ROW + BAR_Y }];
  });
  const ticks = [1, 10, 100, 1000, 10_000, 100_000].filter((t) => x(t) < 97 && Math.log10(t) < top);
  const total = STAGES.reduce((acc, s) => acc + spent(s, timings), 0);
  return (
    <figure className="trace">
      <div className="trace__plot">
        <ol aria-label="How this page was built">
          {STAGES.map((s, i) => {
            const t = spent(s, timings);
            return (
              <li key={s.key} className="trace__row">
                <div className="trace__text">
                  <span>{s.label}</span>
                  <span className="num">
                    {num(e.funnel[s.key])}
                    {t > 0 && <span className="trace__ms"> · {ms(t)}</span>}
                  </span>
                </div>
                <div className="trace__bar" aria-hidden="true">
                  <i style={{ width: `${x(e.funnel[s.key])}%`, animationDelay: `${i * 60}ms` }} />
                </div>
              </li>
            );
          })}
        </ol>
        <div aria-hidden="true">
          <svg viewBox={`0 0 100 ${ROW * STAGES.length}`} preserveAspectRatio="none">
            <path d={dots.map((d, i) => link(dots[i - 1], d)).join('')} />
          </svg>
          {dots.map((d, i) => {
            // The label sits on the side the line does not leave from.
            const next = dots[i + 1];
            const left = d.x > 80 || (next !== undefined && next.x > d.x && d.x > 14);
            return (
              <span key={d.y}>
                <span className="trace__dot" style={{ left: `${d.x}%`, top: d.y }} />
                <span
                  className={`trace__rank trace__rank--${left ? 'left' : 'right'}`}
                  style={{ left: `${d.x}%`, top: d.y }}
                >
                  #{d.rank}
                </span>
              </span>
            );
          })}
        </div>
      </div>
      <div className="trace__axis" aria-hidden="true">
        {ticks.map((t) => (
          <span key={t} style={{ left: `${x(t)}%` }}>
            {num(t)}
          </span>
        ))}
      </div>
      <figcaption>
        <p className="trace__note">
          <span className="trace__key" />
          This story's place at each step, on a log scale. Further left is better.
        </p>
        {total > 0 && (
          <div className="clock">
            <span>Time spent</span>
            <span className="clock__strip" aria-hidden="true">
              {STAGES.filter((s) => s.timing).map((s) => (
                <i key={s.key} style={{ flexGrow: spent(s, timings) }} />
              ))}
            </span>
            <span className="num">{ms(total)} in total</span>
          </div>
        )}
      </figcaption>
    </figure>
  );
}

function moved(e: Explanation): string {
  if (e.explore) return 'given a trial slot';
  if (e.moved_by_rerank === 0) return 'kept its place';
  return e.moved_by_rerank > 0
    ? `moved down ${e.moved_by_rerank} for variety`
    : `moved up ${-e.moved_by_rerank}`;
}

export function ExplainDetails({
  e,
  timings,
}: {
  e: Explanation;
  timings: Record<string, number>;
}) {
  return (
    <>
      <section className="why__section">
        <h3>This page, step by step</h3>
        <Trace e={e} timings={timings} />
      </section>
      <section className="why__section">
        <h3>This story</h3>
        <dl className="rows">
          <div>
            <dt>Found by</dt>
            <dd>{sourceLabel(e.source)}</dd>
          </div>
          <div>
            <dt>Retrieval rank</dt>
            <dd>
              {e.retrieval_rank === null
                ? 'not from retrieval'
                : `#${e.retrieval_rank} (similarity ${e.retrieval_cosine?.toFixed(2)})`}
            </dd>
          </div>
          <div>
            <dt>Ranker rank</dt>
            <dd>#{e.ranker_rank}</dd>
          </div>
          <div>
            <dt>Predicted click chance</dt>
            <dd className="key">{pct(e.p_click)}</dd>
          </div>
          <div>
            <dt>Re-ranking</dt>
            <dd>{moved(e)}</dd>
          </div>
          {e.explore && (
            <div>
              <dt>Exploration</dt>
              <dd>{pct(e.explore_prob ?? 0, 0)} chance of this slot</dd>
            </div>
          )}
        </dl>
      </section>
      {e.because_you_read.length > 0 && (
        <section className="why__section">
          <h3>Because you read</h3>
          <ul className="because">
            {e.because_you_read.map((b) => (
              <li key={b.article_id}>
                <p>{b.title ?? 'An earlier story'}</p>
                <div className="because__scale">
                  <span className="label">{b.kind}</span>
                  <span className="because__track" aria-hidden="true">
                    <i style={{ left: `${Math.max(0, Math.min(1, b.similarity)) * 100}%` }} />
                  </span>
                  <span className="num">
                    <span className="sr-only">similarity </span>
                    {b.similarity.toFixed(2)}
                  </span>
                </div>
              </li>
            ))}
          </ul>
          <p className="because__help">
            Similarity of the two texts, where 1 is identical. “Read” is a story you opened; “topic”
            stands in for one, chosen from the topics you picked.
          </p>
        </section>
      )}
    </>
  );
}

export function ExplainPanel({
  item,
  requestId,
  timings,
  onClose,
}: {
  item: FeedCard | null;
  requestId: string;
  timings: Record<string, number>;
  onClose: () => void;
}) {
  const q = useQuery({
    queryKey: ['explain', requestId, item?.articleId],
    queryFn: () => api.explain(requestId, item!.articleId),
    enabled: item !== null,
    retry: false,
    staleTime: Infinity,
  });
  return (
    <Overlay kind="panel" open={item !== null} title="Why this story?" onClose={onClose}>
      <div className="why">
        {item && <p className="why__headline">{item.title}</p>}
        {q.isPending && <Loading label="Asking the recommender" />}
        {q.isError && (
          <p className="lede why__section">
            {q.error instanceof ApiError && q.error.status === 404
              ? 'There is no explanation for this story. Explanations are kept for 24 hours, and the popularity mode does not make any.'
              : 'Explanations are unavailable right now. Close this and try again in a moment.'}
          </p>
        )}
        {q.data && <ExplainDetails e={q.data} timings={timings} />}
      </div>
    </Overlay>
  );
}
