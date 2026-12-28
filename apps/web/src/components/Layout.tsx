import { useEffect } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router';

import { useMe } from '../lib/session.ts';
import { useTheme } from '../lib/theme.ts';
import { Icon } from './ui.tsx';

export function Mark() {
  return (
    <svg viewBox="0 0 22 22" aria-hidden="true" fill="none" strokeWidth="2.5">
      <path d="M0 3h22M0 8.5h15M0 14h9" stroke="var(--ink)" />
      <path d="M0 19.5h5" stroke="var(--accent)" />
    </svg>
  );
}

const TITLES: Record<string, string> = {
  '/how-it-works': 'How it works',
  '/results': 'Results',
  '/settings': 'Settings',
  '/privacy': 'Privacy',
  '/admin': 'Admin',
  '/design-system': 'Design system',
};

export function Layout() {
  const me = useMe();
  const [theme, toggleTheme] = useTheme();
  const { pathname } = useLocation();
  useEffect(() => {
    const page = TITLES[pathname];
    document.title = page ? `${page} | Winnow` : 'Winnow';
    window.scrollTo?.(0, 0);
  }, [pathname]);
  return (
    <div className="app">
      <a href="#main" className="skip">
        Skip to content
      </a>
      <header className="bar">
        <div className="wrap bar__in">
          <Link to="/" className="wordmark" aria-label="Winnow home">
            <Mark />
            Winnow
          </Link>
          <nav className="nav" aria-label="Main">
            {me.data?.onboarded && (
              <NavLink to="/" end>
                Feed
              </NavLink>
            )}
            <NavLink to="/how-it-works">How it works</NavLink>
            <NavLink to="/results">Results</NavLink>
            {me.data && <NavLink to="/settings">Settings</NavLink>}
          </nav>
          <button
            type="button"
            className="icon-btn"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Use light mode' : 'Use dark mode'}
          >
            <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
          </button>
        </div>
      </header>
      <main id="main" tabIndex={-1}>
        <div className="wrap">
          <Outlet />
        </div>
      </main>
      <footer className="foot">
        <div className="wrap foot__in">
          <p>
            {import.meta.env.MODE === 'sample'
              ? 'This copy runs on sample stories, readers and traffic. The offline results are real.'
              : "Winnow is a student project on recommender systems. Headlines link to the publishers' own sites."}
          </p>
          <nav aria-label="Footer">
            <Link to="/privacy">Privacy</Link>
            <Link to="/design-system">Design system</Link>
            <Link to="/admin">Admin</Link>
          </nav>
        </div>
      </footer>
    </div>
  );
}
