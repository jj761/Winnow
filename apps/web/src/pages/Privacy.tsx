import { CONSENT_VERSION } from '@winnow/shared';

import { PageTitle } from '../components/ui.tsx';

export function Privacy() {
  return (
    <article className="space-y-5 text-[15px] leading-relaxed">
      <PageTitle kicker="Privacy">What Winnow stores, and how to remove it.</PageTitle>
      <Block title="What is collected">
        <ul className="list-disc space-y-1 pl-5">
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
            When each of those happened, that you confirmed you are 18 or over, and which version of
            the consent text you accepted.
          </li>
        </ul>
      </Block>
      <Block title="What is not collected">
        No names, emails, phone numbers or accounts. No IP addresses: rate limits use a salted hash
        that is thrown away within minutes, and request logs keep only the method, path and status
        code. No precise location, and no tracking on other sites. Winnow sets one cookie and loads
        nothing from third parties.
      </Block>
      <Block title="Why">
        To recommend news to you, and to measure how well the recommender works. Only totals
        (counts, click rates) are ever published. Raw logs are never published or shared.
      </Block>
      <Block title="How long">
        Until the project ends, plus 30 days. Then all of it is deleted.
      </Block>
      <Block title="How to delete it">
        Settings → Delete my data removes your record, feed history, events and feature state at
        once, and signs you out. Totals per article or per topic hold no ID and stay. “Reset me”
        clears your history and topics but keeps you signed in.
      </Block>
      <p className="text-xs text-muted">Consent version {CONSENT_VERSION}.</p>
    </article>
  );
}

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section>
      <h2 className="mb-1 font-serif text-xl">{title}</h2>
      <div className="text-ink/90">{children}</div>
    </section>
  );
}
