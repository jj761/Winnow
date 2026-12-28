import type { FeedMode } from '@winnow/shared';

/** The For you / Popular choice, kept in localStorage so it survives a reload. */
const MODE_KEY = 'winnow:mode';

export function storedMode(): FeedMode {
  try {
    return localStorage.getItem(MODE_KEY) === 'baseline' ? 'baseline' : 'winnow';
  } catch {
    return 'winnow';
  }
}

export function saveMode(m: FeedMode): void {
  try {
    localStorage.setItem(MODE_KEY, m);
  } catch {
    // private browsing: the choice just lasts for this visit
  }
}

/** "Delete my data" forgets this too, so nothing about the reader stays in the browser. */
export function forgetMode(): void {
  try {
    localStorage.removeItem(MODE_KEY);
  } catch {
    // nothing stored
  }
}
