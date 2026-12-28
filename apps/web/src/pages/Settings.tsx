import { MIN_TOPICS } from '@winnow/shared';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useState, type ReactNode } from 'react';
import { Link, Navigate, useNavigate } from 'react-router';

import { Picked, TopicPicker } from '../components/TopicPicker.tsx';
import { Banner, Button, Loading, Overlay, PageHead, Toast } from '../components/ui.tsx';
import { api } from '../lib/api.ts';
import { events } from '../lib/events.ts';
import { forgetMode } from '../lib/mode.ts';
import { useMe, useSetMe } from '../lib/session.ts';

const TOAST_MS = 10_000;

export function Settings() {
  const me = useMe();
  if (me.isPending) return <Loading />;
  if (!me.data) return <Navigate to="/" replace />;
  return (
    <div className="settings">
      <PageHead title="Your feed, your data." />
      {me.data.onboarded && <TopicsSection saved={me.data.topics} />}
      <DeviceSection />
      <ResetSection />
      <DeleteSection />
      <section>
        <h2 className="section-title">Privacy</h2>
        <div className="settings__body">
          <p>
            The{' '}
            <Link to="/privacy" className="link">
              privacy notice
            </Link>{' '}
            lists everything Winnow stores, and for how long.
          </p>
        </div>
      </section>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="section-title">{title}</h2>
      <div className="settings__body">{children}</div>
    </section>
  );
}

function TopicsSection({ saved }: { saved: string[] }) {
  const setMe = useSetMe();
  const [topics, setTopics] = useState(saved);
  const [undoTo, setUndoTo] = useState<string[] | null>(null);
  const save = useMutation({
    mutationFn: (next: string[]) => api.setTopics(next),
    onSuccess: setMe,
  });
  const changed = [...topics].sort().join() !== [...saved].sort().join();
  useEffect(() => {
    if (undoTo === null) return;
    const t = setTimeout(() => setUndoTo(null), TOAST_MS);
    return () => clearTimeout(t);
  }, [undoTo]);
  return (
    <Section title="Topics">
      <div className="topics-wrap">
        <TopicPicker small value={topics} onChange={setTopics} />
        <Picked n={topics.length} />
      </div>
      {save.error && <Banner tone="error">{save.error.message}</Banner>}
      <Button
        variant="quiet"
        disabled={!changed || topics.length < MIN_TOPICS}
        busy={save.isPending}
        onClick={() => save.mutate(topics, { onSuccess: () => setUndoTo(saved) })}
      >
        Save topics
      </Button>
      {undoTo && (
        <Toast
          onUndo={() => {
            setTopics(undoTo);
            save.mutate(undoTo);
            setUndoTo(null);
          }}
        >
          Saved.
        </Toast>
      )}
    </Section>
  );
}

function DeviceSection() {
  const make = useMutation({ mutationFn: api.deviceCode });
  return (
    <Section title="Use on another device">
      <p>
        Get a code, then type it on the other device's first screen. It works once, for 10 minutes.
      </p>
      {make.data && (
        <p className="code" role="status">
          <b aria-label="Device code">{make.data.code}</b>
          <span>
            Expires at{' '}
            {new Date(make.data.expiresAt).toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
            })}
          </span>
        </p>
      )}
      {make.error && <Banner tone="error">{make.error.message}</Banner>}
      <Button variant="quiet" busy={make.isPending} onClick={() => make.mutate()}>
        {make.data ? 'Get a new code' : 'Get a code'}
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
    <Section title="Start over">
      <p>
        Clears your reading history and topics, but keeps this device signed in. Use it to see how
        Winnow treats a brand-new reader.
      </p>
      <Button variant="quiet" onClick={() => setConfirm(true)}>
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
        Your history, topics and learned preferences are removed. You will pick topics again.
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
      forgetMode();
      setMe(null);
      void navigate('/');
    },
  });
  return (
    <Section title="Delete everything">
      <p>
        Removes all that Winnow holds about you, on every device, and signs you out. This cannot be
        undone.
      </p>
      <Button variant="destructive" onClick={() => setConfirm(true)}>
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
        Your ID, topics, feed history, views, clicks and learned preferences are deleted for good.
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
    <Overlay kind="dialog" open={open} title={title} onClose={onCancel}>
      <p>{children}</p>
      {error && <Banner tone="error">{error}</Banner>}
      <div className="dialog-actions">
        <Button variant="quiet" onClick={onCancel}>
          Cancel
        </Button>
        <Button variant={danger ? 'destructive' : 'primary'} busy={pending} onClick={onConfirm}>
          {action}
        </Button>
      </div>
    </Overlay>
  );
}
