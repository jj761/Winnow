/** One story in three sizes, its "hidden" state, and the loading skeleton. */
import type { FeedCard } from '@winnow/shared';
import { useEffect, useRef, useState, type CSSProperties } from 'react';

import { events } from '../lib/events.ts';
import { ago, categoryLabel } from '../lib/format.ts';
import { layout, type Cell, type Size } from '../lib/river.ts';
import type { ViewTracker } from '../lib/views.ts';

/** How long "Not interested" can be taken back before it is sent. */
export const UNDO_MS = 10_000;

export function StoryView({
  item,
  size,
  className = '',
  innerRef,
  onOpen,
  onExplain,
  onHide,
}: {
  item: FeedCard;
  size: Size;
  className?: string;
  innerRef?: React.Ref<HTMLElement>;
  onOpen?: () => void;
  onExplain?: (() => void) | undefined;
  onHide: () => void;
}) {
  const category = categoryLabel(item.category);
  return (
    <article ref={innerRef} className={`story story--${size} ${className}`}>
      <p className="story__meta">
        {item.source && <span className="story__source">{item.source}</span>}
        {item.publishedAt && <time dateTime={item.publishedAt}>{ago(item.publishedAt)}</time>}
        {category && <span className="label">{category}</span>}
        {item.explore && <span className="story__new">New to you</span>}
      </p>
      <div className="story__body">
        <h3 className="story__title">
          <a href={item.href} target="_blank" rel="noopener" onClick={onOpen}>
            {item.title}
          </a>
        </h3>
        {item.summary && <p className="story__summary">{item.summary}</p>}
      </div>
      <div className="story__actions">
        {onExplain && (
          <button type="button" className="story__why" onClick={onExplain}>
            Why this?
          </button>
        )}
        <button type="button" className="story__no" onClick={onHide}>
          Not interested
        </button>
      </div>
    </article>
  );
}

export function HiddenStory({
  onUndo,
  focus = true,
}: {
  onUndo?: (() => void) | undefined;
  focus?: boolean;
}) {
  const undo = useRef<HTMLButtonElement>(null);
  // The button that was pressed is gone, so focus moves to its replacement.
  useEffect(() => {
    if (focus) undo.current?.focus({ preventScroll: true });
  }, [focus]);
  return (
    <div className="story-hidden" role="status">
      <span>Hidden. You will see fewer stories like this.</span>
      {onUndo && (
        <button ref={undo} type="button" onClick={onUndo}>
          Undo
        </button>
      )}
    </div>
  );
}

const cellProps = (c: Cell) => ({
  className: [
    c.size === 'lead' && 'lead',
    c.first && 'first',
    c.last && 'last',
    c.top && 'row-1',
    c.side && 'side',
  ]
    .filter(Boolean)
    .join(' '),
  style: { '--span': c.span } as CSSProperties,
});

function Story({
  item,
  cell,
  requestId,
  tracker,
  onExplain,
}: {
  item: FeedCard;
  cell: Cell;
  requestId: string;
  tracker: ViewTracker | null;
  onExplain?: ((item: FeedCard) => void) | undefined;
}) {
  const ref = useRef<HTMLElement>(null);
  const [state, setState] = useState<'shown' | 'undoable' | 'gone'>('shown');
  const cancel = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (state !== 'shown' || !ref.current || !tracker) return;
    return tracker.observe(ref.current, {
      requestId,
      articleId: item.articleId,
      position: item.position,
    });
  }, [state, tracker, requestId, item.articleId, item.position]);

  const hide = () => {
    cancel.current = events.hold(
      { type: 'not_interested', articleId: item.articleId, requestId, position: item.position },
      UNDO_MS,
      () => setState('gone'),
    );
    setState('undoable');
  };
  const undo = () => {
    cancel.current?.();
    setState('shown');
  };

  return (
    <li {...cellProps(cell)}>
      {state === 'shown' ? (
        <StoryView
          item={item}
          size={cell.size}
          innerRef={ref}
          onOpen={() =>
            events.clicked({ articleId: item.articleId, requestId, position: item.position })
          }
          onExplain={onExplain && (() => onExplain(item))}
          onHide={hide}
        />
      ) : (
        <HiddenStory onUndo={state === 'undoable' ? undo : undefined} />
      )}
    </li>
  );
}

export function River({
  items,
  label,
  withLead,
  ...rest
}: {
  items: FeedCard[];
  label: string;
  withLead: boolean;
  requestId: string;
  tracker: ViewTracker | null;
  onExplain?: ((item: FeedCard) => void) | undefined;
}) {
  const cells = layout(items.length, withLead);
  return (
    <ol className="river" aria-label={label}>
      {items.map((item, i) => (
        <Story key={item.articleId} item={item} cell={cells[i]!} {...rest} />
      ))}
    </ol>
  );
}

const Bone = ({ w, h }: { w: string; h?: string }) => (
  <span className="bone" style={{ width: w, height: h, marginBottom: '0.45em' }} />
);

/** The same grid as the page it stands in for, so nothing jumps when the stories arrive. */
export function RiverSkeleton({ n = 11, withLead = true }: { n?: number; withLead?: boolean }) {
  return (
    <div role="status">
      <span className="sr-only">Picking stories</span>
      <ol className="river" aria-hidden="true">
        {layout(n, withLead).map((c, i) => (
          <li key={i} {...cellProps(c)}>
            <div className={`story story--${c.size}`}>
              <Bone w="45%" h="12px" />
              <div className="story__title" style={{ marginTop: 8 }}>
                <Bone w="96%" />
                <Bone w="88%" />
                {c.size === 'lead' && <Bone w="54%" />}
              </div>
              <div style={{ marginTop: 8, minHeight: c.size === 'lead' ? 160 : 72 }}>
                <Bone w="92%" h="12px" />
                <Bone w="70%" h="12px" />
              </div>
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
