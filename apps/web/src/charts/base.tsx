/** What every chart shares: its measured width, the tooltip, and the figure with its table. */
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';

import { Table } from '../components/ui.tsx';

export function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const measure = () => el.clientWidth > 0 && setWidth(el.clientWidth);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

export interface Tip {
  x: number;
  y: number;
  title: string;
  rows: Array<[string, string]>;
}

/** Mouse, touch and keyboard all open the same tooltip. */
export function hover(tip: Tip, set: (t: Tip | null) => void) {
  return {
    className: 'hit',
    tabIndex: 0,
    role: 'img',
    'aria-label': `${tip.title}: ${tip.rows.map(([k, v]) => `${k} ${v}`).join(', ')}`,
    onPointerEnter: () => set(tip),
    onPointerLeave: () => set(null),
    onFocus: () => set(tip),
    onBlur: () => set(null),
  };
}

export function Tooltip({ tip, width }: { tip: Tip | null; width: number }) {
  if (!tip) return null;
  const right = tip.x > width / 2;
  return (
    <div
      className="tip"
      aria-hidden="true"
      style={{
        left: tip.x,
        top: tip.y,
        transform: `translate(${right ? 'calc(-100% - 12px)' : '12px'}, -50%)`,
      }}
    >
      <b>{tip.title}</b>
      {tip.rows.map(([k, v]) => (
        <span key={k}>
          {k} <span className="num">{v}</span>
        </span>
      ))}
    </div>
  );
}

export function Figure({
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
  const [asTable, setAsTable] = useState(false);
  return (
    <section className="fig">
      <div className="fig__text">
        <h2 className="section-title">{title}</h2>
        {takeaway}
      </div>
      <div className="fig__main">
        {asTable ? <Table {...table} /> : children}
        <button
          type="button"
          className="link fig__toggle"
          aria-label={`${asTable ? 'Show as chart' : 'Show as table'}: ${title}`}
          onClick={() => setAsTable(!asTable)}
        >
          {asTable ? 'Show as chart' : 'Show as table'}
        </button>
      </div>
    </section>
  );
}
