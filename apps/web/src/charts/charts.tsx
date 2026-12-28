/** The charts, drawn directly in SVG at the measured width, so text never scales or scrolls. */
import { useState } from 'react';

import { num } from '../lib/format.ts';
import { hover, Tooltip, useWidth, type Tip } from './base.tsx';

type Pt = [number, number];
const path = (pts: Pt[]) => pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x} ${y}`).join('');

// ------------------------------------------------------------------ horizontal bars
export interface BarRow {
  name: string;
  full?: string;
  value: number;
  lo?: number;
  hi?: number;
  ours?: boolean;
}

export function Bars({
  rows,
  max,
  ticks,
  digits = 3,
  metric,
}: {
  rows: BarRow[];
  max: number;
  ticks: number[];
  digits?: number;
  metric: string;
}) {
  const [ref, w] = useWidth();
  const [tip, setTip] = useState<Tip | null>(null);
  const narrow = w < 520;
  const left = narrow ? 0 : 172;
  const row = narrow ? 50 : 38;
  const right = 56;
  const x = (v: number) => left + (v / max) * (w - left - right);
  const h = rows.length * row;
  return (
    <div ref={ref} className="chart">
      <svg height={h + 40} viewBox={`0 0 ${w} ${h + 40}`} role="group" aria-label={metric}>
        {ticks.map((t) => (
          <g key={t}>
            <line className={t === 0 ? 'base' : 'grid'} x1={x(t)} x2={x(t)} y1={0} y2={h} />
            <text x={x(t)} y={h + 18} textAnchor={t === 0 && narrow ? 'start' : 'middle'}>
              {t}
            </text>
          </g>
        ))}
        <text className="axis-name" x={w} y={h + 36} textAnchor="end">
          {metric}
        </text>
        {rows.map((r, i) => {
          const y = i * row + (narrow ? 32 : row / 2);
          return (
            <g key={r.name}>
              <text
                className={`name ${r.ours ? 'ours' : ''}`}
                x={narrow ? 0 : left - 14}
                y={narrow ? y - 14 : y + 5}
                textAnchor={narrow ? 'start' : 'end'}
              >
                {r.name}
              </text>
              <rect
                className={`bar ${r.ours ? 'ours' : ''}`}
                x={left}
                y={y - 6}
                width={x(r.value) - left}
                height={12}
              />
              {r.lo !== undefined && r.hi !== undefined && (
                <path
                  className="err"
                  d={`M${x(r.lo)} ${y}H${x(r.hi)}M${x(r.lo)} ${y - 9}V${y + 9}M${x(r.hi)} ${y - 9}V${y + 9}`}
                />
              )}
              <text className="val" x={x(r.hi ?? r.value) + 8} y={y + 5}>
                {r.value.toFixed(digits)}
              </text>
              <rect
                {...hover(
                  {
                    x: x(r.value),
                    y,
                    title: r.full ?? r.name,
                    rows: [
                      [metric, r.value.toFixed(4)],
                      ...(r.lo !== undefined && r.hi !== undefined
                        ? ([['95% interval', `${r.lo.toFixed(4)} to ${r.hi.toFixed(4)}`]] as Array<
                            [string, string]
                          >)
                        : []),
                    ],
                  },
                  setTip,
                )}
                x={0}
                y={i * row}
                width={w}
                height={row}
              />
            </g>
          );
        })}
      </svg>
      <Tooltip tip={tip} width={w} />
    </div>
  );
}

// ------------------------------------------------------------------ lines over ordered levels
export interface LineSeries {
  name: string;
  style: 's1' | 's2' | 's3';
  values: Array<number | null>;
}

export function Lines({
  levels,
  series,
  domain,
  ticks,
  xName,
  yName,
  reference,
}: {
  levels: string[];
  series: LineSeries[];
  domain: Pt;
  ticks: number[];
  xName: string;
  yName: string;
  reference?: { value: number; label: string } | undefined;
}) {
  const [ref, w] = useWidth();
  const [tip, setTip] = useState<Tip | null>(null);
  const narrow = w < 520;
  const [l, r, t, b] = [44, narrow ? 12 : 148, 24, 48];
  const h = narrow ? 320 : 360;
  const step = (w - l - r) / Math.max(levels.length - 1, 1);
  const x = (i: number) => l + i * step;
  const y = (v: number) => t + ((domain[1] - v) / (domain[1] - domain[0])) * (h - t - b);
  return (
    <div ref={ref} className="chart">
      <svg height={h} viewBox={`0 0 ${w} ${h}`} role="group" aria-label={`${yName} by ${xName}`}>
        <text className="axis-name" x={0} y={10}>
          {yName}
        </text>
        {ticks.map((v) => (
          <g key={v}>
            <line className="grid" x1={l} x2={w - r} y1={y(v)} y2={y(v)} />
            <text x={l - 10} y={y(v) + 4} textAnchor="end">
              {v.toFixed(2)}
            </text>
          </g>
        ))}
        {levels.map((lv, i) => (
          <text key={lv} x={x(i)} y={h - b + 20} textAnchor="middle">
            {lv}
          </text>
        ))}
        <text className="axis-name" x={w - r} y={h - 8} textAnchor="end">
          {xName}
        </text>
        {reference && (
          <g>
            <line
              className="base"
              strokeDasharray="1 4"
              x1={l}
              x2={w - r}
              y1={y(reference.value)}
              y2={y(reference.value)}
            />
            <text className="axis-name" x={w - r} y={y(reference.value) + 16} textAnchor="end">
              {reference.label}
            </text>
          </g>
        )}
        {series.map((s) => {
          const pts = s.values.flatMap((v, i): Pt[] => (v === null ? [] : [[x(i), y(v)]]));
          const end = pts.at(-1);
          return (
            <g key={s.name}>
              <path className={`line ${s.style}`} d={path(pts)} />
              {pts.map(([px, py]) => (
                <circle key={px} className={`dot ${s.style}`} cx={px} cy={py} r={4} />
              ))}
              {end && (
                <text
                  className={`name ${s.style === 's1' ? 'ours' : ''}`}
                  x={narrow ? end[0] : end[0] + 14}
                  y={narrow ? end[1] - 12 : end[1] + 5}
                  textAnchor={narrow ? 'end' : 'start'}
                >
                  {s.name}
                </text>
              )}
            </g>
          );
        })}
        {tip && <line className="base" x1={tip.x} x2={tip.x} y1={t} y2={h - b} />}
        {levels.map((lv, i) => (
          <rect
            key={lv}
            {...hover(
              {
                x: x(i),
                y: h / 2,
                title: `${xName}: ${lv}`,
                rows: series.flatMap((s): Array<[string, string]> => {
                  const v = s.values[i];
                  return v == null ? [] : [[s.name, v.toFixed(4)]];
                }),
              },
              setTip,
            )}
            x={x(i) - step / 2}
            y={t}
            width={step}
            height={h - t - b}
          />
        ))}
      </svg>
      <Tooltip tip={tip} width={w} />
    </div>
  );
}

// ------------------------------------------------------------------ accuracy against variety
export function Tradeoff({
  points,
}: {
  points: Array<{ lambda: number; ndcg: number; ild: number; chosen: boolean }>;
}) {
  const [ref, w] = useWidth();
  const [tip, setTip] = useState<Tip | null>(null);
  const narrow = w < 520;
  const [l, r, t, b] = [52, narrow ? 20 : 32, 40, 48];
  const h = narrow ? 320 : 340;
  const span = (vs: number[]): Pt => {
    const pad = (Math.max(...vs) - Math.min(...vs)) * 0.12 || 0.001;
    return [Math.min(...vs) - pad, Math.max(...vs) + pad];
  };
  const [x0, x1] = span(points.map((p) => p.ild));
  const [y0, y1] = span(points.map((p) => p.ndcg));
  const x = (v: number) => l + ((v - x0) / (x1 - x0)) * (w - l - r);
  const y = (v: number) => t + ((y1 - v) / (y1 - y0)) * (h - t - b);
  const nice = (a: number, z: number, step: number) => {
    const out: number[] = [];
    for (let v = Math.ceil(a / step) * step; v <= z; v += step) out.push(v);
    return out;
  };
  return (
    <div ref={ref} className="chart">
      <svg
        height={h}
        viewBox={`0 0 ${w} ${h}`}
        role="group"
        aria-label="Accuracy against variety, one point per λ"
      >
        <text className="axis-name" x={0} y={10}>
          Accuracy (nDCG@10)
        </text>
        {nice(y0, y1, 0.002).map((v) => (
          <g key={v}>
            <line className="grid" x1={l} x2={w - r} y1={y(v)} y2={y(v)} />
            <text x={l - 8} y={y(v) + 4} textAnchor="end">
              {v.toFixed(3)}
            </text>
          </g>
        ))}
        {nice(x0, x1, 0.005).map((v) => (
          <text key={v} x={x(v)} y={h - b + 20} textAnchor="middle">
            {v.toFixed(3)}
          </text>
        ))}
        <text className="axis-name" x={w - r} y={h - 8} textAnchor="end">
          More variety (ILD@10) →
        </text>
        <path className="line s1" d={path(points.map((p): Pt => [x(p.ild), y(p.ndcg)]))} />
        {points.map((p, i) => {
          const [px, py] = [x(p.ild), y(p.ndcg)];
          const below = p.chosen || i === points.length - 1;
          return (
            <g key={p.lambda}>
              <circle
                className={`dot s1 ${p.chosen ? 'fill' : ''}`}
                cx={px}
                cy={py}
                r={p.chosen ? 6 : 4}
              />
              {/* The curve falls to the right, so labels sit in the free corner above it, and the
                  chosen and last ones below. A label with no room is left to the tooltip. */}
              {(below || i === 0 || px - x(points[i - 1]!.ild) > 36) && (
                <text
                  className={p.chosen ? 'name ours halo' : 'halo'}
                  x={below ? px - 12 : px + 6}
                  y={below ? py + (p.chosen ? 20 : 16) : py - 9}
                  textAnchor={below ? 'end' : 'start'}
                >
                  {p.chosen ? `λ ${p.lambda}, the live setting` : `λ ${p.lambda}`}
                </text>
              )}
              <circle
                {...hover(
                  {
                    x: px,
                    y: py,
                    title: `λ ${p.lambda}`,
                    rows: [
                      ['nDCG@10', p.ndcg.toFixed(4)],
                      ['ILD@10', p.ild.toFixed(4)],
                    ],
                  },
                  setTip,
                )}
                cx={px}
                cy={py}
                r={18}
              />
            </g>
          );
        })}
      </svg>
      <Tooltip tip={tip} width={w} />
    </div>
  );
}

// ------------------------------------------------------------------ latency against size, log-log
export function Latency({
  points,
}: {
  points: Array<{ size: number; hnsw: number; exact: number; recall: number }>;
}) {
  const [ref, w] = useWidth();
  const [tip, setTip] = useState<Tip | null>(null);
  const narrow = w < 520;
  const [l, r, t, b] = [48, narrow ? 16 : 164, 24, 48];
  const h = narrow ? 320 : 340;
  const [x0, x1] = [Math.log10(7000), Math.log10(1_100_000)];
  const [y0, y1] = [Math.log10(0.4), Math.log10(100)];
  const x = (v: number) => l + ((Math.log10(v) - x0) / (x1 - x0)) * (w - l - r);
  const y = (v: number) => t + ((y1 - Math.log10(v)) / (y1 - y0)) * (h - t - b);
  const series = [
    { key: 'exact', name: 'Exact search', style: 's2' },
    { key: 'hnsw', name: 'HNSW index', style: 's1' },
  ] as const;
  return (
    <div ref={ref} className="chart">
      <svg height={h} viewBox={`0 0 ${w} ${h}`} role="group" aria-label="Search time by index size">
        <text className="axis-name" x={0} y={10}>
          Median search time, ms (log scale)
        </text>
        {[1, 10, 100].map((v) => (
          <g key={v}>
            <line className="grid" x1={l} x2={w - r} y1={y(v)} y2={y(v)} />
            <text x={l - 10} y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {(
          [
            [10_000, '10k'],
            [100_000, '100k'],
            [1_000_000, '1M'],
          ] as const
        ).map(([v, label]) => (
          <text key={v} x={x(v)} y={h - b + 20} textAnchor="middle">
            {label}
          </text>
        ))}
        <text className="axis-name" x={w - r} y={h - 8} textAnchor="end">
          Articles in the index (log scale)
        </text>
        {series.map((s) => {
          const last = points.at(-1);
          return (
            <g key={s.key}>
              <path
                className={`line ${s.style}`}
                d={path(points.map((p): Pt => [x(p.size), y(p[s.key])]))}
              />
              {points.map((p) => (
                <circle
                  key={p.size}
                  className={`dot ${s.style}`}
                  cx={x(p.size)}
                  cy={y(p[s.key])}
                  r={4}
                />
              ))}
              {last && (
                <text
                  className={`name ${s.style === 's1' ? 'ours' : ''}`}
                  x={x(last.size) + (narrow ? 0 : 14)}
                  y={y(last[s.key]) + (narrow ? -12 : 5)}
                  textAnchor={narrow ? 'end' : 'start'}
                >
                  {s.name}, {last[s.key].toFixed(1)} ms
                </text>
              )}
            </g>
          );
        })}
        {points.map((p) => (
          <rect
            key={p.size}
            {...hover(
              {
                x: x(p.size),
                y: h / 2,
                title: `${num(p.size)} articles`,
                rows: [
                  ['Exact', `${p.exact.toFixed(2)} ms`],
                  ['HNSW', `${p.hnsw.toFixed(2)} ms`],
                  ['HNSW recall@500', p.recall.toFixed(3)],
                ],
              },
              setTip,
            )}
            x={x(p.size) - 28}
            y={t}
            width={56}
            height={h - t - b}
          />
        ))}
      </svg>
      <Tooltip tip={tip} width={w} />
    </div>
  );
}
