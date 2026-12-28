import { CONSENT_VERSION } from '@winnow/shared';
import type { ReactNode } from 'react';

import { PageHead } from '../components/ui.tsx';

export function Privacy() {
  return (
    <article>
      <PageHead title="What Winnow stores, and how to remove it.">
        <p className="lede">Consent version {CONSENT_VERSION}.</p>
      </PageHead>
      <div className="article">
        <Block title="What is collected">
          <ul>
            <li>
              A random ID, made when you accept the consent screen and kept in a cookie page scripts
              cannot read. It is not linked to a name, email, phone number or account.
            </li>
            <li>The topics you pick.</li>
            <li>
              Which stories each feed page showed and in what order, which ones you viewed (at least
              half on screen for a second), clicked or marked “not interested”, and roughly how long
              you were away after a click.
            </li>
            <li>
              When each of those happened, that you confirmed you are 18 or over, and which version
              of the consent text you accepted.
            </li>
          </ul>
        </Block>
        <Block title="What is not collected">
          <p>No names, emails, phone numbers or accounts.</p>
          <p>
            No IP addresses: rate limits use a salted hash that is thrown away within minutes, and
            request logs keep only the method, path and status code.
          </p>
          <p>
            No precise location, and no tracking on other sites. Winnow sets one cookie and loads
            nothing from third parties.
          </p>
        </Block>
        <Block title="Why">
          <p>
            To recommend news to you, and to measure how well the recommender works. Only totals
            (counts, click rates) are ever published. Raw logs are never published or shared.
          </p>
        </Block>
        <Block title="How long">
          <p>Until the project ends, plus 30 days. Then all of it is deleted.</p>
        </Block>
        <Block title="How to delete it">
          <p>
            “Delete my data” in Settings removes your record, feed history, events and feature state
            at once, and signs you out. Totals per article or per topic hold no ID and stay, and
            your views and clicks are kept for two days as counts per article and time, with no ID,
            so the system can check its own numbers.
          </p>
          <p>“Reset me” clears your history and topics but keeps you signed in.</p>
        </Block>
      </div>
    </article>
  );
}

function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="entry">
      <h2 className="section-title">{title}</h2>
      <div className="prose">{children}</div>
    </section>
  );
}
