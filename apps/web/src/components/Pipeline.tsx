/**
 * The pipeline drawn as threads: 64 stories enter, most stop at a stage, and the ones that end
 * on the page run through in the accent colour. Two dashed threads join late: the fresh stories
 * in the exploration slots. The shape is a drawing, not a count.
 */

export interface Station {
  title: string;
  count: string;
  body: string;
}

const LEN = 1200;
const DEPTH = 240;
const AT = [0, 200, 400, 600, 800, 1000];
const STUB = 26;

const spread = (n: number, width: number) =>
  Array.from({ length: n }, (_, i) => DEPTH / 2 - width / 2 + (n > 1 ? (i * width) / (n - 1) : 0));

interface Thread {
  points: Array<[number, number]>;
  kind: 'in' | 'out' | 'try';
}

function weave(): Thread[] {
  const start = spread(64, DEPTH);
  const found = spread(20, 150);
  const ranked = spread(20, 150);
  const kept = spread(8, 78);
  const page = spread(10, 100);
  const threads: Thread[] = [];
  for (let i = 0; i < 64; i++) {
    const y0 = start[i]!;
    const points: Thread['points'] = [
      [AT[0]!, y0],
      [AT[1]!, y0],
    ];
    const f = i % 3 === 1 ? (i - 1) / 3 : -1;
    if (f < 0 || f >= 20) {
      points.push([AT[1]! + STUB, y0]);
      threads.push({ points, kind: 'out' });
      continue;
    }
    points.push([AT[2]! - 40, found[f]!]);
    // The ranker changes the order: a fixed shuffle (7 and 20 share no factor).
    const r = (f * 7 + 3) % 20;
    points.push([AT[3]! - 40, ranked[r]!], [AT[3]!, ranked[r]!]);
    // The first eight, but one is skipped for variety and the ninth moves up.
    const k = r < 5 ? r : r === 5 ? -1 : r - 1;
    if (k < 0 || k >= 8) {
      points.push([AT[3]! + STUB, ranked[r]!]);
      threads.push({ points, kind: 'out' });
      continue;
    }
    const slot = k + (k >= 3 ? 1 : 0) + (k >= 7 ? 1 : 0); // slots 4 and 9 are held back
    points.push([AT[4]! - 60, kept[k]!], [AT[5]!, page[slot]!], [LEN, page[slot]!]);
    threads.push({ points, kind: 'in' });
  }
  for (const [slot, from] of [
    [3, DEPTH - 8],
    [8, DEPTH + 4],
  ] as const) {
    threads.push({
      points: [
        [AT[4]! - 40, from],
        [AT[4]!, from],
        [AT[5]!, page[slot]!],
        [LEN, page[slot]!],
      ],
      kind: 'try',
    });
  }
  return threads.sort((a, b) => Number(a.kind !== 'out') - Number(b.kind !== 'out'));
}

const THREADS = weave();

function toPath(points: Thread['points'], down: boolean): string {
  const p = (a: number, b: number) => (down ? `${b} ${a}` : `${a} ${b}`);
  return points
    .map(([a, b], i) => {
      if (i === 0) return `M${p(a, b)}`;
      const [pa, pb] = points[i - 1]!;
      if (pb === b) return `L${p(a, b)}`;
      const mid = (pa + a) / 2;
      return `C${p(mid, pb)} ${p(mid, b)} ${p(a, b)}`;
    })
    .join('');
}

export function Threads({ down = false }: { down?: boolean }) {
  return (
    <svg
      className="threads"
      viewBox={down ? `0 0 ${DEPTH + 8} ${LEN}` : `0 -4 ${LEN} ${DEPTH + 12}`}
      role="img"
      aria-label="Many stories enter; a few are found, ranked and balanced; two fresh ones join; ten reach the page."
    >
      {THREADS.map((t, i) => (
        <path key={i} className={t.kind} d={toPath(t.points, down)} />
      ))}
      {AT.slice(1).map((a) => (
        <path
          key={a}
          className="gate"
          d={down ? `M0 ${a}H${DEPTH + 8}` : `M${a} -4V${DEPTH + 8}`}
        />
      ))}
    </svg>
  );
}

export function Pipeline({ stations }: { stations: Station[] }) {
  const list = (
    <ol className="pipe__stations">
      {stations.map((s) => (
        <li key={s.title}>
          <b>{s.title}</b>
          <span className="num">{s.count}</span>
          <span>{s.body}</span>
        </li>
      ))}
    </ol>
  );
  return (
    <figure className="pipe">
      <div className="pipe--across">
        <Threads />
        {list}
      </div>
      <div className="pipe--down">
        <Threads down />
        {list}
      </div>
    </figure>
  );
}
