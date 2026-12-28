/** Light is the default; the reader's choice is kept in localStorage (index.html applies it). */
import { useState } from 'react';

export type Theme = 'light' | 'dark';

const KEY = 'winnow:theme';
const BAR: Record<Theme, string> = { light: '#f5f1e8', dark: '#15140f' };

export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset['theme'] === 'dark' ? 'dark' : 'light',
  );
  const toggle = () => {
    const next: Theme = theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset['theme'] = next;
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', BAR[next]);
    try {
      localStorage.setItem(KEY, next);
    } catch {
      // private browsing: the choice lasts for this visit
    }
    setTheme(next);
  };
  return [theme, toggle];
}
