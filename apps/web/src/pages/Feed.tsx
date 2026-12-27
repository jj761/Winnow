import type { FeedCard as Card, FeedMode, FeedResponse } from '@winnow/shared';
import { useInfiniteQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { ExplainSheet } from '../components/ExplainSheet.tsx';
import { FeedCard } from '../components/FeedCard.tsx';
import { Button, Notice, Spinner } from '../components/ui.tsx';
import { api } from '../lib/api.ts';
import { events } from '../lib/events.ts';
import { ViewTracker } from '../lib/views.ts';

const MODE_KEY = 'winnow:mode';
const MAX_PAGES = 50;

function storedMode(): FeedMode {
  try {
    return localStorage.getItem(MODE_KEY) === 'baseline' ? 'baseline' : 'winnow';
  } catch {
    return 'winnow';
  }
}

export function Feed() {
  const [mode, setMode] = useState<FeedMode>(storedMode);
  const [explaining, setExplaining] = useState<{ item: Card; page: FeedResponse } | null>(null);
  const [tracker] = useState(
    () =>
      new ViewTracker((t) =>
        events.push({
          type: 'view',
          articleId: t.articleId,
          requestId: t.requestId,
          position: t.position,
        }),
      ),
  );
  useEffect(() => () => tracker.disconnect(), [tracker]);
  const qc = useQueryClient();

  const feed = useInfiniteQuery({
    queryKey: ['feed', mode],
    queryFn: ({ pageParam }) => api.feed(pageParam, mode),
    initialPageParam: 1,
    getNextPageParam: (last) =>
      last.items.length > 0 && last.page < MAX_PAGES ? last.page + 1 : undefined,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  });

  const sentinel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = sentinel.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(
      ([e]) => {
        if (e?.isIntersecting && feed.hasNextPage && !feed.isFetchingNextPage) {
          void feed.fetchNextPage();
        }
      },
      { rootMargin: '600px 0px' },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [feed]);

  const switchMode = (m: FeedMode) => {
    if (m === mode) return;
    try {
      localStorage.setItem(MODE_KEY, m);
    } catch {
      // private browsing: the choice just lasts for this visit
    }
    setMode(m);
  };

  const pages = feed.data?.pages ?? [];
  const fallback = pages[0]?.fallback === true;
  const empty = feed.isSuccess && pages.every((p) => p.items.length === 0);

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between gap-3">
        <div
          role="radiogroup"
          aria-label="Feed mode"
          className="inline-flex rounded-full border border-line bg-card p-1 text-sm"
        >
          {(
            [
              ['winnow', 'For you'],
              ['baseline', 'Popular'],
            ] as const
          ).map(([m, label]) => (
            <button
              key={m}
              type="button"
              role="radio"
              aria-checked={mode === m}
              onClick={() => switchMode(m)}
              className={`min-h-9 rounded-full px-4 transition ${
                mode === m ? 'bg-ink text-paper' : 'text-muted hover:text-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <Button
          variant="ghost"
          onClick={() => void qc.resetQueries({ queryKey: ['feed', mode] })}
          disabled={feed.isFetching}
        >
          Refresh
        </Button>
      </div>

      {mode === 'baseline' && (
        <p className="text-sm text-muted">
          The popularity baseline: the most clicked stories, mixed with your topics. Nothing is
          personalised, so you can compare it with “For you”.
        </p>
      )}
      {fallback && (
        <Notice tone="warn">
          The recommender is busy, so these are simply the most popular stories right now.
        </Notice>
      )}

      {feed.isPending && <Spinner label="Picking stories" />}
      {feed.isError && (
        <div className="space-y-3">
          <Notice tone="warn">Could not load the feed: {feed.error.message}</Notice>
          <Button variant="secondary" onClick={() => void feed.refetch()}>
            Try again
          </Button>
        </div>
      )}
      {empty && (
        <p className="py-10 text-center text-muted">
          No stories yet. New articles arrive every few minutes; try again soon.
        </p>
      )}

      <ol className="space-y-3" aria-label="Stories">
        {pages.flatMap((page) =>
          page.items.map((item) => (
            <FeedCard
              key={`${page.requestId}:${item.articleId}`}
              item={item}
              requestId={page.requestId}
              tracker={tracker}
              explainable={!page.fallback && page.mode === 'winnow'}
              onExplain={(it) => setExplaining({ item: it, page })}
            />
          )),
        )}
      </ol>

      <div ref={sentinel} aria-hidden="true" />
      {feed.isFetchingNextPage && <Spinner label="More stories" />}
      {feed.hasNextPage && !feed.isFetchingNextPage && pages.length > 0 && (
        <div className="flex justify-center">
          <Button variant="secondary" onClick={() => void feed.fetchNextPage()}>
            Load more
          </Button>
        </div>
      )}
      {feed.isSuccess && !feed.hasNextPage && !empty && (
        <p className="py-6 text-center text-sm text-muted">That's everything for now.</p>
      )}

      <ExplainSheet
        item={explaining?.item ?? null}
        requestId={explaining?.page.requestId ?? ''}
        timings={explaining?.page.timingsMs ?? {}}
        onClose={() => setExplaining(null)}
      />
    </div>
  );
}
