import { NavLink, Outlet } from 'react-router';

import { useMe } from '../lib/session.ts';

const link = ({ isActive }: { isActive: boolean }) =>
  `rounded-full px-2.5 py-2 text-sm whitespace-nowrap transition ${
    isActive ? 'bg-ink text-paper' : 'text-muted hover:text-ink'
  }`;

export function Layout() {
  const me = useMe();
  const signedIn = me.data?.onboarded === true;
  return (
    <div className="mx-auto flex min-h-dvh max-w-2xl flex-col px-4 sm:px-6">
      <header className="sticky top-0 z-30 -mx-4 flex items-center justify-between gap-3 border-b border-line bg-paper/90 px-4 py-2 backdrop-blur sm:-mx-6 sm:px-6">
        <NavLink to="/" className="flex items-center gap-2 py-2" aria-label="Winnow home">
          <svg viewBox="0 0 32 32" className="size-7" aria-hidden="true">
            <rect width="32" height="32" rx="7" className="fill-accent" />
            <path d="M8 9h16l-5 7v6l-6 2v-8z" className="fill-paper" />
          </svg>
          <span className="font-serif text-xl tracking-tight max-sm:sr-only">Winnow</span>
        </NavLink>
        <nav aria-label="Main" className="-mr-2 flex items-center gap-0.5 overflow-x-auto">
          {signedIn && (
            <NavLink to="/" end className={link}>
              Feed
            </NavLink>
          )}
          <NavLink to="/how-it-works" className={link}>
            How it works
          </NavLink>
          <NavLink to="/results" className={link}>
            Results
          </NavLink>
          {me.data && (
            <NavLink to="/settings" className={link} aria-label="Settings">
              <span aria-hidden="true">⚙</span>
              <span className="sr-only sm:not-sr-only sm:ml-1">Settings</span>
            </NavLink>
          )}
        </nav>
      </header>
      <main className="flex-1 py-6">
        <Outlet />
      </main>
      <footer className="border-t border-line py-6 text-xs text-muted">
        <p>
          Winnow is a student project on recommender systems. Headlines link to the publishers' own
          sites.{' '}
          <NavLink to="/privacy" className="underline">
            Privacy
          </NavLink>
        </p>
      </footer>
    </div>
  );
}
