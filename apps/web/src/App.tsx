import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, Suspense, useEffect, useState, type ComponentType } from 'react';
import { BrowserRouter, Link, Route, Routes } from 'react-router';

import { Layout } from './components/Layout.tsx';
import { Banner, Button, Loading, PageHead } from './components/ui.tsx';
import { events } from './lib/events.ts';
import { useMe } from './lib/session.ts';
import { Consent } from './pages/Consent.tsx';
import { Feed } from './pages/Feed.tsx';
import { HowItWorks } from './pages/HowItWorks.tsx';
import { Onboarding } from './pages/Onboarding.tsx';
import { Privacy } from './pages/Privacy.tsx';
import { Settings } from './pages/Settings.tsx';

// Loaded on demand, so the feed's first load stays small.
const Results = lazy(() => import('./pages/Results.tsx').then((m) => ({ default: m.Results })));
const Admin = lazy(() => import('./pages/Admin.tsx').then((m) => ({ default: m.Admin })));
const DesignSystem = lazy(() =>
  import('./pages/DesignSystem.tsx').then((m) => ({ default: m.DesignSystem })),
);
const StoryPage =
  import.meta.env.MODE === 'sample'
    ? lazy(() => import('./sample/StoryPage.tsx').then((m) => ({ default: m.StoryPage })))
    : null;

const later = (Page: ComponentType) => (
  <Suspense fallback={<Loading />}>
    <Page />
  </Suspense>
);

/** Consent first, then topics, then the feed. */
export function Home() {
  const me = useMe();
  if (me.isPending) return <Loading />;
  if (me.isError) {
    return (
      <div className="stack">
        <Banner tone="error">Winnow is not reachable right now.</Banner>
        <Button variant="quiet" onClick={() => void me.refetch()}>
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
    <PageHead title="Nothing here.">
      <p className="lede">
        This address does not match a page.{' '}
        <Link to="/" className="link">
          Back to the feed
        </Link>
      </p>
    </PageHead>
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="how-it-works" element={<HowItWorks />} />
        <Route path="results" element={later(Results)} />
        <Route path="settings" element={<Settings />} />
        <Route path="privacy" element={<Privacy />} />
        <Route path="admin" element={later(Admin)} />
        <Route path="design-system" element={later(DesignSystem)} />
        {StoryPage && <Route path="story/:id" element={later(StoryPage)} />}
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
