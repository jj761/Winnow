import type { FeedCard, FeedMode, FeedResponse } from '@winnow/shared';
import { useInfiniteQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { ExplainPanel } from '../components/Explain.tsx';
import { River, RiverSkeleton } from '../components/Story.tsx';
import { Banner, Button, Icon, Segmented } from '../components/ui.tsx';
import { api } from '../lib/api.ts';
import { events } from '../lib/events.ts';
import { ms } from '../lib/format.ts';
import { ViewTracker } from '../lib/views.ts';

const MODE_KEY = 'winnow:mode';
const MAX_PAGES = 50;
const MODES = [
  ['winnow', 'For you'],
  ['baseline', 'Popular'],
] as const;

function storedMode(): FeedMode {
  try {
    return localStorage.getItem(MODE_KEY) === 'baseline' ? 'baseline' : 'winnow';
  } catch {
    return 'winnow';
  }
}

export function Feed() {
  const [mode, setMode] = useState<FeedMode>(storedMode);
  const [explaining, setExplaining] = useState<{ item: FeedCard; page: FeedResponse } | null>(null);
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
      (entries) => {
        // A busy page delivers several changes at once; only the last one is current.
        const e = entries.at(-1);
        // After a failed page the reader asks for the next try, so a dead API is not hammered.
        const ready = feed.hasNextPage && !feed.isFetchingNextPage && !feed.isFetchNextPageError;
        if (e?.isIntersecting && ready) void feed.fetchNextPage();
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
  const refresh = () => {
    window.scrollTo?.(0, 0);
    void qc.resetQueries({ queryKey: ['feed', mode] });
  };

  const pages = feed.data?.pages ?? [];
  const filled = pages.filter((p) => p.items.length > 0);
  const empty = feed.isSuccess && filled.length === 0;
  const took = pages[0]?.timingsMs['total'];

  return (
    <div className="feed">
      <h1 className="sr-only">Your feed</h1>
      <div className="feed-bar">
        <Segmented label="Feed mode" value={mode} options={MODES} onChange={switchMode} />
        <div className="feed-bar__right">
          {took !== undefined && !pages[0]?.fallback && (
            <p className="feed-bar__time">
              Picked in <span className="num">{ms(took)}</span>
            </p>
          )}
          <Button variant="plain" onClick={refresh} disabled={feed.isFetching}>
            <Icon name="refresh" />
            Refresh
          </Button>
        </div>
      </div>

      {mode === 'baseline' && (
        <p className="feed-note">
          The popularity baseline: the most clicked stories, the same for everyone with your topics.
          Compare it with “For you”.
        </p>
      )}
      {pages[0]?.fallback && (
        <Banner>
          The recommender is busy, so this page shows the most popular stories instead. Refresh in a
          minute to get your own picks.
        </Banner>
      )}

      {feed.isPending && <RiverSkeleton />}
      {feed.isError && pages.length === 0 && (
        <div className="stack">
          <Banner tone="error">Could not load the feed. {feed.error.message}</Banner>
          <Button variant="quiet" onClick={() => void feed.refetch()}>
            Try again
          </Button>
        </div>
      )}
      {empty && (
        <div className="feed-end">
          <p>No stories yet. New articles arrive every few minutes.</p>
          <div>
            <Button variant="quiet" onClick={refresh}>
              Check again
            </Button>
          </div>
        </div>
      )}

      {filled.map((page) => (
        <section key={page.requestId} className="edition">
          <div className={page.page > 1 ? 'edition__head' : 'sr-only'}>
            <h2>Page {page.page}</h2>
            {page.timingsMs['total'] !== undefined && page.page > 1 && !page.fallback && (
              <span>
                Picked in <span className="num">{ms(page.timingsMs['total'])}</span>
              </span>
            )}
          </div>
          <River
            items={page.items}
            label={`Stories, page ${page.page}`}
            withLead={page.page === 1}
            requestId={page.requestId}
            tracker={tracker}
            onExplain={
              !page.fallback && page.mode === 'winnow'
                ? (item) => setExplaining({ item, page })
                : undefined
            }
          />
        </section>
      ))}

      <div ref={sentinel} aria-hidden="true" />
      {feed.isFetchingNextPage && (
        <div className="edition">
          <RiverSkeleton n={3} withLead={false} />
        </div>
      )}
      {feed.isFetchNextPageError && (
        <div className="feed-more stack">
          <Banner tone="error">Could not load more stories.</Banner>
          <Button variant="quiet" onClick={() => void feed.fetchNextPage()}>
            Try again
          </Button>
        </div>
      )}
      {feed.hasNextPage && !feed.isFetching && !feed.isFetchNextPageError && filled.length > 0 && (
        <div className="feed-more">
          <Button variant="quiet" onClick={() => void feed.fetchNextPage()}>
            Load more
          </Button>
        </div>
      )}
      {feed.isSuccess && !feed.hasNextPage && !empty && (
        <div className="feed-end">
          <p>That's everything for now.</p>
          <div>
            <Button variant="quiet" onClick={refresh}>
              Refresh the feed
            </Button>
          </div>
        </div>
      )}

      <ExplainPanel
        item={explaining?.item ?? null}
        requestId={explaining?.page.requestId ?? ''}
        timings={explaining?.page.timingsMs ?? {}}
        onClose={() => setExplaining(null)}
      />
    </div>
  );
}
