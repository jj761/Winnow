/** Small display helpers. */

const CATEGORY_LABELS: Record<string, string> = {
  news: 'News',
  sports: 'Sports',
  finance: 'Money',
  entertainment: 'Entertainment',
  lifestyle: 'Lifestyle',
  health: 'Health',
  foodanddrink: 'Food',
  travel: 'Travel',
  autos: 'Cars',
  movies: 'Movies',
  music: 'Music',
  tv: 'TV',
  weather: 'Weather',
  video: 'Video',
  kids: 'Kids',
};

export const categoryLabel = (c: string | null): string | null =>
  c === null ? null : (CATEGORY_LABELS[c] ?? c);

/** "just now", "12 min", "3 h", "2 d". */
export function ago(iso: string | null, now = Date.now()): string {
  if (iso === null) return '';
  const s = Math.max(0, (now - new Date(iso).getTime()) / 1000);
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

export const SOURCE_LABELS: Record<string, string> = {
  ann: 'Similar to what you read',
  topic: 'From one of your topics',
  fresh: 'Just published',
  trending: 'Popular with readers now',
  explore: "Fresh story we're trying",
  baseline: 'Popular now',
  fallback: 'Popular now',
};

export const sourceLabel = (s: string): string => SOURCE_LABELS[s] ?? s;

export const pct = (x: number, digits = 1): string => `${(x * 100).toFixed(digits)}%`;

export const num = (x: number): string => x.toLocaleString('en-US');

export const ms = (x: number | null | undefined, digits = 1): string =>
  x == null ? '–' : `${x.toFixed(digits)} ms`;
