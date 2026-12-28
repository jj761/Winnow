/**
 * The broadsheet grid. A page of n stories becomes full rows on a six-column grid: threes, with
 * one or two rows of two where n does not divide, so no row is left with a hole.
 */
export type Size = 'lead' | 'standard' | 'compact';

export interface Cell {
  size: Size;
  span: number;
  /** First and last in its row, and whether it touches the top of the grid. */
  first: boolean;
  last: boolean;
  top: boolean;
  /** Stacked beside the lead. */
  side: boolean;
}

/** How many stories go in each row: 17 gives 2, 3, 3, 3, 3, 3. */
export function rowsOf(n: number): number[] {
  if (n <= 3) return n > 0 ? [n] : [];
  const twos = (3 - (n % 3)) % 3;
  const threes = Array<number>((n - 2 * twos) / 3).fill(3);
  return [...(twos > 0 ? [2] : []), ...threes, ...(twos > 1 ? [2] : [])];
}

export function layout(n: number, withLead: boolean): Cell[] {
  const cells: Cell[] = [];
  const lead = withLead && n >= 4;
  if (lead) {
    cells.push({ size: 'lead', span: 4, first: true, last: false, top: true, side: false });
    for (let i = 0; i < 2; i++) {
      cells.push({
        size: 'compact',
        span: 2,
        first: false,
        last: true,
        top: i === 0,
        side: true,
      });
    }
  }
  rowsOf(n - cells.length).forEach((k, row) => {
    for (let i = 0; i < k; i++) {
      cells.push({
        size: k < 3 ? 'standard' : 'compact',
        span: 6 / k,
        first: i === 0,
        last: i === k - 1,
        top: row === 0 && !lead,
        side: false,
      });
    }
  });
  return cells;
}
