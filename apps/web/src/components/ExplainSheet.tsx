/** "Why this?": the request's funnel, with stage timings, and how this one article got through. */
import type { FeedCard } from '@winnow/shared';
import { useQuery } from '@tanstack/react-query';

import { api, ApiError, type Explanation } from '../lib/api.ts';
import { num, pct, sourceLabel } from '../lib/format.ts';
import { Sheet, Spinner } from './ui.tsx';

const STAGES: Array<{ key: keyof Explanation['funnel']; label: string; timing?: string[] }> = [
  { key: 'pool', label: 'Live articles' },
  { key: 'candidates', label: 'Candidates found', timing: ['state', 'user_tower', 'candidates'] },
  { key: 'ranked', label: 'Scored by the ranker', timing: ['features', 'ranker'] },
  { key: 'reranked', label: 'Re-ranked for variety', timing: ['rerank'] },
  { key: 'shown', label: 'Shown to you' },
];

export function Funnel({
  funnel,
  timings,
}: {
  funnel: Explanation['funnel'];
  timings: Record<string, number>;
}) {
  const max = Math.log10(Math.max(funnel.pool, 2));
  return (
    <ol className="space-y-2" aria-label="How this page was built">
      {STAGES.map((s, i) => {
        const n = funnel[s.key];
        const width = Math.max(6, (Math.log10(Math.max(n, 1) + 1) / (max + 0.0001)) * 100);
        const ms = s.timing?.reduce((acc, k) => acc + (timings[k] ?? 0), 0);
        return (
          <li key={s.key}>
            <div className="mb-1 flex items-baseline justify-between text-sm">
              <span>{s.label}</span>
              <span className="font-mono text-xs text-muted">
                {num(n)}
                {ms !== undefined && ms > 0 && ` · ${ms.toFixed(1)} ms`}
              </span>
            </div>
            <div className="h-2.5 overflow-hidden rounded-full bg-paper">
              <div
                className="h-full origin-left rounded-full bg-accent"
                style={{
                  width: `${Math.min(width, 100)}%`,
                  animation: `grow 600ms ${i * 120}ms cubic-bezier(.2,.7,.2,1) both`,
                }}
              />
            </div>
          </li>
        );
      })}
    </ol>
  );
}

export function ExplainSheet({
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
    <Sheet open={item !== null} title="Why this story?" onClose={onClose}>
      {item && <p className="mb-4 font-serif text-lg leading-snug">{item.title}</p>}
      {q.isPending && <Spinner label="Asking the recommender" />}
      {q.isError && (
        <p className="text-sm text-muted">
          {q.error instanceof ApiError && q.error.status === 404
            ? 'There is no explanation for this story. Explanations are kept for 24 hours, and the popularity mode does not make any.'
            : 'Explanations are unavailable right now.'}
        </p>
      )}
      {q.data && <Details e={q.data} timings={timings} />}
    </Sheet>
  );
}

function Details({ e, timings }: { e: Explanation; timings: Record<string, number> }) {
  const rows: Array<[string, string]> = [
    ['Found by', sourceLabel(e.source)],
    [
      'Retrieval rank',
      e.retrieval_rank === null
        ? 'not from retrieval'
        : `#${e.retrieval_rank} (similarity ${e.retrieval_cosine?.toFixed(2)})`,
    ],
    ['Ranker rank', `#${e.ranker_rank}`],
    ['Predicted click chance', pct(e.p_click)],
    [
      'Re-ranking',
      e.moved_by_rerank === 0
        ? 'kept its place'
        : e.moved_by_rerank > 0
          ? `moved down ${e.moved_by_rerank} for variety`
          : `moved up ${-e.moved_by_rerank}`,
    ],
  ];
  if (e.explore) {
    rows.push(['Exploration', `a fresh story tried out (chance ${pct(e.explore_prob ?? 0, 0)})`]);
  }
  return (
    <div className="space-y-6">
      <section>
        <h3 className="mb-3 text-xs font-medium tracking-wider text-muted uppercase">
          This page, step by step
        </h3>
        <Funnel funnel={e.funnel} timings={timings} />
      </section>
      <section>
        <h3 className="mb-2 text-xs font-medium tracking-wider text-muted uppercase">This story</h3>
        <dl className="divide-y divide-line text-sm">
          {rows.map(([k, v]) => (
            <div key={k} className="flex justify-between gap-4 py-2">
              <dt className="text-muted">{k}</dt>
              <dd className="text-right">{v}</dd>
            </div>
          ))}
        </dl>
      </section>
      {e.because_you_read.length > 0 && (
        <section>
          <h3 className="mb-2 text-xs font-medium tracking-wider text-muted uppercase">
            Because you read
          </h3>
          <ul className="space-y-2 text-sm">
            {e.because_you_read.map((b) => (
              <li key={b.article_id} className="rounded-2xl bg-paper px-4 py-3">
                <span className="font-serif">{b.title ?? 'An earlier story'}</span>
                <span className="ml-2 font-mono text-xs text-muted">
                  {b.kind === 'topic' ? 'a pick for your topics, ' : ''}similarity{' '}
                  {b.similarity.toFixed(2)}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
