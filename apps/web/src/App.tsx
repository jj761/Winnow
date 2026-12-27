import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, Suspense, useEffect, useState } from 'react';
import { BrowserRouter, Link, Route, Routes } from 'react-router';

import { Layout } from './components/Layout.tsx';
import { Button, Notice, PageTitle, Spinner } from './components/ui.tsx';
import { events } from './lib/events.ts';
import { useMe } from './lib/session.ts';
import { Consent } from './pages/Consent.tsx';
import { Feed } from './pages/Feed.tsx';
import { HowItWorks } from './pages/HowItWorks.tsx';
import { Onboarding } from './pages/Onboarding.tsx';
import { Privacy } from './pages/Privacy.tsx';
import { Settings } from './pages/Settings.tsx';

// Charts and the dashboard are loaded on demand, so the feed's first load stays small.
const Results = lazy(() => import('./pages/Results.tsx').then((m) => ({ default: m.Results })));
const Admin = lazy(() => import('./pages/Admin.tsx').then((m) => ({ default: m.Admin })));

/** Consent first, then topics, then the feed. */
export function Home() {
  const me = useMe();
  if (me.isPending) return <Spinner />;
  if (me.isError) {
    return (
      <div className="space-y-3">
        <Notice tone="warn">Winnow is not reachable right now.</Notice>
        <Button variant="secondary" onClick={() => void me.refetch()}>
          Try again
        </Button>
      </div>
    );
  }
  if (me.data === null) return <Consent />;
  if (!me.data.onboarded) return <Onboarding />;
  return <Feed />;
}

function NotFound() {
  return (
    <div className="space-y-4">
      <PageTitle kicker="404">Nothing here.</PageTitle>
      <Link to="/" className="text-accent underline">
        Back to the feed
      </Link>
    </div>
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="how-it-works" element={<HowItWorks />} />
        <Route
          path="results"
          element={
            <Suspense fallback={<Spinner />}>
              <Results />
            </Suspense>
          }
        />
        <Route path="settings" element={<Settings />} />
        <Route path="privacy" element={<Privacy />} />
        <Route
          path="admin"
          element={
            <Suspense fallback={<Spinner />}>
              <Admin />
            </Suspense>
          }
        />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}

export function App() {
  const [client] = useState(() => new QueryClient({ defaultOptions: { queries: { retry: 1 } } }));
  useEffect(() => events.listen(), []);
  return (
    <QueryClientProvider client={client}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
