import type { FeedCard as Card } from '@winnow/shared';
import { useEffect, useRef, useState } from 'react';

import { events } from '../lib/events.ts';
import { ago, categoryLabel } from '../lib/format.ts';
import type { ViewTracker } from '../lib/views.ts';

export function FeedCard({
  item,
  requestId,
  tracker,
  explainable,
  onExplain,
}: {
  item: Card;
  requestId: string;
  tracker: ViewTracker | null;
  explainable: boolean;
  onExplain: (item: Card) => void;
}) {
  const ref = useRef<HTMLElement>(null);
  const [hidden, setHidden] = useState(false);

  useEffect(() => {
    if (!ref.current || !tracker) return;
    return tracker.observe(ref.current, {
      requestId,
      articleId: item.articleId,
      position: item.position,
    });
  }, [tracker, requestId, item.articleId, item.position]);

  if (hidden) {
    return (
      <li className="rounded-3xl border border-dashed border-line px-5 py-4 text-sm text-muted">
        Hidden. You will see fewer stories like this.
      </li>
    );
  }

  const category = categoryLabel(item.category);
  return (
    <li>
      <article
        ref={ref}
        className="group rounded-3xl border border-line bg-card p-5 transition hover:border-muted/60"
        data-article-id={item.articleId}
      >
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted">
          {item.source && <span className="font-medium text-ink/80">{item.source}</span>}
          {item.publishedAt && <time dateTime={item.publishedAt}>{ago(item.publishedAt)}</time>}
          {category && (
            <span className="rounded-full bg-paper px-2 py-0.5 text-[11px] tracking-wide uppercase">
              {category}
            </span>
          )}
          {item.explore && (
            <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[11px] text-accent">
              New to you
            </span>
          )}
        </p>
        <h2 className="mt-2 font-serif text-xl leading-snug text-pretty">
          <a
            href={item.href}
            target="_blank"
            rel="noopener"
            onClick={() =>
              events.clicked({ articleId: item.articleId, requestId, position: item.position })
            }
            className="decoration-accent/50 underline-offset-4 hover:underline"
          >
            {item.title}
          </a>
        </h2>
        {item.summary && (
          <p className="mt-2 line-clamp-3 text-[15px] leading-relaxed text-muted">{item.summary}</p>
        )}
        <div className="mt-3 -mb-2 flex items-center justify-end gap-1 text-sm">
          {explainable && (
            <button
              type="button"
              onClick={() => onExplain(item)}
              className="min-h-11 rounded-full px-3 text-accent hover:bg-accent-soft"
            >
              Why this?
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              events.push({
                type: 'not_interested',
                articleId: item.articleId,
                requestId,
                position: item.position,
              });
              setHidden(true);
            }}
            className="min-h-11 rounded-full px-3 text-muted hover:bg-paper hover:text-ink"
          >
            Not interested
          </button>
        </div>
      </article>
    </li>
  );
}
