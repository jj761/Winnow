import { MIN_TOPICS } from '@winnow/shared';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import { Link, Navigate, useNavigate } from 'react-router';

import { TopicPicker } from '../components/TopicPicker.tsx';
import { Button, Notice, PageTitle, Sheet, Spinner } from '../components/ui.tsx';
import { api } from '../lib/api.ts';
import { events } from '../lib/events.ts';
import { useMe, useSetMe } from '../lib/session.ts';

export function Settings() {
  const me = useMe();
  if (me.isPending) return <Spinner />;
  if (!me.data) return <Navigate to="/" replace />;
  return (
    <div className="space-y-6">
      <PageTitle kicker="Settings">Your feed, your data.</PageTitle>
      {me.data.onboarded && <TopicsSection initial={me.data.topics} />}
      <DeviceSection />
      <ResetSection />
      <DeleteSection />
      <p className="text-sm text-muted">
        What is stored and for how long:{' '}
        <Link to="/privacy" className="underline">
          privacy notice
        </Link>
        .
      </p>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-3 rounded-3xl border border-line bg-card p-5">
      <h2 className="font-serif text-xl">{title}</h2>
      {children}
    </section>
  );
}

function TopicsSection({ initial }: { initial: string[] }) {
  const setMe = useSetMe();
  const [topics, setTopics] = useState(initial);
  const save = useMutation({ mutationFn: api.setTopics, onSuccess: setMe });
  const changed = [...topics].sort().join() !== [...initial].sort().join();
  return (
    <Section title="Topics">
      <TopicPicker value={topics} onChange={setTopics} />
      {save.isSuccess && !changed && <Notice>Saved.</Notice>}
      <Button
        variant="secondary"
        disabled={!changed || topics.length < MIN_TOPICS || save.isPending}
        onClick={() => save.mutate(topics)}
      >
        Save topics
      </Button>
    </Section>
  );
}

function DeviceSection() {
  const make = useMutation({ mutationFn: api.deviceCode });
  return (
    <Section title="Use Winnow on another device">
      <p className="text-sm text-muted">
        Get a one-time code, then enter it on the other device's first screen. It works once, for 10
        minutes.
      </p>
      {make.data ? (
        <p className="rounded-2xl bg-paper px-4 py-3">
          <span className="font-mono text-2xl tracking-[0.3em]" aria-label="Device code">
            {make.data.code}
          </span>
          <span className="block text-xs text-muted">
            Expires at {new Date(make.data.expiresAt).toLocaleTimeString()}
          </span>
        </p>
      ) : null}
      <Button variant="secondary" disabled={make.isPending} onClick={() => make.mutate()}>
        {make.data ? 'New code' : 'Get a code'}
      </Button>
    </Section>
  );
}

function ResetSection() {
  const setMe = useSetMe();
  const navigate = useNavigate();
  const [confirm, setConfirm] = useState(false);
  const reset = useMutation({
    mutationFn: async () => {
      await events.flush();
      return api.reset();
    },
    onSuccess: (me) => {
      setConfirm(false);
      setMe(me);
      void navigate('/');
    },
  });
  return (
    <Section title="Start fresh">
      <p className="text-sm text-muted">
        Forget your reading history and topics, but keep this device signed in. Handy for seeing how
        Winnow treats a brand-new reader.
      </p>
      <Button variant="secondary" onClick={() => setConfirm(true)}>
        Reset me
      </Button>
      <Confirm
        open={confirm}
        title="Reset your history?"
        action="Reset"
        pending={reset.isPending}
        error={reset.error?.message}
        onCancel={() => setConfirm(false)}
        onConfirm={() => reset.mutate()}
      >
        Your history, topics and feature state are removed. You will pick topics again.
      </Confirm>
    </Section>
  );
}

function DeleteSection() {
  const setMe = useSetMe();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [confirm, setConfirm] = useState(false);
  const del = useMutation({
    mutationFn: api.deleteMe,
    onSuccess: () => {
      setConfirm(false);
      qc.clear();
      setMe(null);
      void navigate('/');
    },
  });
  return (
    <Section title="Delete my data">
      <p className="text-sm text-muted">
        Removes everything Winnow holds about you, on every device, and signs you out. This cannot
        be undone.
      </p>
      <Button variant="danger" onClick={() => setConfirm(true)}>
        Delete my data
      </Button>
      <Confirm
        open={confirm}
        title="Delete all your data?"
        action="Delete everything"
        danger
        pending={del.isPending}
        error={del.error?.message}
        onCancel={() => setConfirm(false)}
        onConfirm={() => del.mutate()}
      >
        Your ID, topics, feed history, views, clicks and feature state are deleted for good.
      </Confirm>
    </Section>
  );
}

function Confirm({
  open,
  title,
  action,
  danger = false,
  pending,
  error,
  onCancel,
  onConfirm,
  children,
}: {
  open: boolean;
  title: string;
  action: string;
  danger?: boolean;
  pending: boolean;
  error: string | undefined;
  onCancel: () => void;
  onConfirm: () => void;
  children: ReactNode;
}) {
  return (
    <Sheet open={open} title={title} onClose={onCancel}>
      <p className="text-[15px]">{children}</p>
      {error && (
        <div className="mt-3">
          <Notice tone="warn">{error}</Notice>
        </div>
      )}
      <div className="mt-5 flex flex-wrap justify-end gap-2">
        <Button variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
        <Button variant={danger ? 'danger' : 'primary'} disabled={pending} onClick={onConfirm}>
          {pending ? 'Working…' : action}
        </Button>
      </div>
    </Sheet>
  );
}
