/** The consent screen. Nothing is stored before "I agree". */
import { useMutation } from '@tanstack/react-query';
import { useState } from 'react';
import { Link } from 'react-router';

import { Threads } from '../components/Pipeline.tsx';
import { Banner, Button, Icon } from '../components/ui.tsx';
import { api, ApiError } from '../lib/api.ts';
import { useSetMe } from '../lib/session.ts';

export function Consent() {
  const setMe = useSetMe();
  const [adult, setAdult] = useState(false);
  const [code, setCode] = useState('');
  const agree = useMutation({ mutationFn: api.consent, onSuccess: (r) => setMe(r.me) });
  const claim = useMutation({ mutationFn: api.claimCode, onSuccess: setMe });

  return (
    <div className="consent">
      <div className="consent__pitch">
        <h1 className="title">News picked for you, and shown how.</h1>
        <p className="lede">
          Winnow reads about 180 news feeds and picks twenty stories for you. Ask “Why this?” on any
          of them and it shows the working, with the real numbers from your page. It is a student
          research project on recommender systems, and it is free.
        </p>
        <div className="consent__fig">
          <Threads />
        </div>
      </div>

      <div>
        <dl className="terms">
          <div>
            <dt>What Winnow stores</dt>
            <dd>
              <ul>
                <li>the topics you pick</li>
                <li>the stories you open, and roughly how long you are away</li>
                <li>which stories you mark “not interested”</li>
                <li>which stories you were shown and viewed, and when</li>
              </ul>
            </dd>
          </div>
          <div>
            <dt>Where it is stored</dt>
            <dd>
              In Winnow's own database, under a random ID kept in a cookie. No name, email, phone
              number, precise location or IP address.
            </dd>
          </div>
          <div>
            <dt>Why</dt>
            <dd>
              To recommend stories to you and to measure how well that works. Only totals are ever
              published.
            </dd>
          </div>
          <div>
            <dt>For how long</dt>
            <dd>Until the project ends, plus 30 days.</dd>
          </div>
          <div>
            <dt>How to delete it</dt>
            <dd>Delete everything at any time in Settings.</dd>
          </div>
        </dl>

        <div className="consent__agree">
          <p>
            <Link to="/privacy" className="link">
              Read the full privacy notice
            </Link>
          </p>
          <label className="check">
            <input type="checkbox" checked={adult} onChange={(e) => setAdult(e.target.checked)} />
            <span>I am 18 or older, and I agree to the above.</span>
          </label>
          {agree.error && <Banner tone="error">{agree.error.message}</Banner>}
          <Button disabled={!adult} busy={agree.isPending} onClick={() => agree.mutate()}>
            {agree.isPending ? 'Starting' : 'I agree, continue'}
          </Button>
        </div>

        <details className="other-device">
          <summary>Already use Winnow on another device?</summary>
          <form
            className="field-row"
            onSubmit={(e) => {
              e.preventDefault();
              claim.mutate(code.trim());
            }}
          >
            <div className="field">
              <label htmlFor="claim-code">Eight-character code</label>
              <input
                id="claim-code"
                value={code}
                onChange={(e) => setCode(e.target.value.toUpperCase())}
                maxLength={8}
                autoComplete="off"
                aria-invalid={claim.isError || undefined}
                aria-describedby={claim.isError ? 'claim-error' : undefined}
              />
            </div>
            <Button
              type="submit"
              variant="quiet"
              disabled={code.trim().length !== 8}
              busy={claim.isPending}
            >
              Use code
            </Button>
          </form>
          {claim.error && (
            <p id="claim-error" className="field__error" role="alert">
              <Icon name="fail" />
              {claim.error instanceof ApiError && claim.error.code === 'invalid_code'
                ? 'That code is wrong or has expired. Get a new one in Settings on the other device.'
                : claim.error.message}
            </p>
          )}
        </details>
      </div>
    </div>
  );
}
