/** The consent screen. Nothing is stored before "I agree". */
import { useMutation } from '@tanstack/react-query';
import { useState } from 'react';
import { Link } from 'react-router';

import { Button, Notice, PageTitle } from '../components/ui.tsx';
import { api, ApiError } from '../lib/api.ts';
import { useSetMe } from '../lib/session.ts';

export function Consent() {
  const setMe = useSetMe();
  const [adult, setAdult] = useState(false);
  const [code, setCode] = useState('');
  const agree = useMutation({ mutationFn: api.consent, onSuccess: (r) => setMe(r.me) });
  const claim = useMutation({ mutationFn: api.claimCode, onSuccess: setMe });

  return (
    <div className="space-y-8">
      <PageTitle kicker="Before you start">News picked for you, and shown how.</PageTitle>

      <section className="space-y-4 rounded-3xl border border-line bg-card p-5 text-[15px] leading-relaxed">
        <p>
          Winnow is a student research project on recommendation systems. It learns which news you
          like from what you read here, and can show you why it picked each story.
        </p>
        <dl className="grid gap-3">
          <Item term="What we collect">
            A random ID kept in a cookie, the topics you pick, which stories you were shown, viewed,
            clicked or hid, rough time away after a click, and when.
          </Item>
          <Item term="What we never collect">
            No name, email, phone number, account, precise location or IP address.
          </Item>
          <Item term="Why">
            To recommend stories to you and to measure how well the recommender works. Only totals
            are ever published.
          </Item>
          <Item term="How long">Until the project ends, plus 30 days.</Item>
          <Item term="How to delete">Settings → Delete my data, at any time.</Item>
        </dl>
        <p className="text-sm text-muted">
          The full details are in the{' '}
          <Link to="/privacy" className="underline">
            privacy notice
          </Link>
          .
        </p>
      </section>

      <div className="space-y-4">
        <label className="flex cursor-pointer items-start gap-3 text-[15px]">
          <input
            type="checkbox"
            checked={adult}
            onChange={(e) => setAdult(e.target.checked)}
            className="mt-1 size-5 accent-accent"
          />
          <span>I am 18 or older, and I agree to the above.</span>
        </label>
        {agree.error && <Notice tone="warn">{agree.error.message}</Notice>}
        <Button
          className="w-full sm:w-auto"
          disabled={!adult || agree.isPending}
          onClick={() => agree.mutate()}
        >
          {agree.isPending ? 'Starting…' : 'I agree, continue'}
        </Button>
      </div>

      <details className="rounded-2xl border border-line px-5 py-3 text-sm">
        <summary className="cursor-pointer py-1 text-muted">
          Already use Winnow on another device?
        </summary>
        <form
          className="mt-3 flex flex-wrap gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            claim.mutate(code);
          }}
        >
          <label className="sr-only" htmlFor="claim-code">
            Device code
          </label>
          <input
            id="claim-code"
            value={code}
            onChange={(e) => setCode(e.target.value.toUpperCase())}
            maxLength={8}
            placeholder="8-letter code"
            autoComplete="off"
            className="min-h-11 flex-1 rounded-full border border-line bg-card px-4 font-mono tracking-widest uppercase"
          />
          <Button
            type="submit"
            variant="secondary"
            disabled={code.trim().length !== 8 || claim.isPending}
          >
            Use code
          </Button>
        </form>
        {claim.error && (
          <p className="mt-2 text-danger">
            {claim.error instanceof ApiError && claim.error.code === 'invalid_code'
              ? 'That code is wrong or has expired.'
              : claim.error.message}
          </p>
        )}
      </details>
    </div>
  );
}

function Item({ term, children }: { term: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs font-medium tracking-wider text-muted uppercase">{term}</dt>
      <dd>{children}</dd>
    </div>
  );
}
