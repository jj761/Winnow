/** The explainer: one request through the funnel, in plain language. */
import { Link } from 'react-router';

import { PageTitle } from '../components/ui.tsx';

const STEPS = [
  {
    n: '~12,000',
    title: 'The pool',
    body: 'Every ten minutes Winnow reads about 180 news feeds. Each new headline is turned into a list of numbers (an embedding) that captures what it is about, gets a predicted category, and joins the pool. Copies of the same story from different outlets are spotted and set aside.',
  },
  {
    n: '500',
    title: 'Finding candidates',
    body: 'A “two-tower” model turns your recent reading into the same kind of numbers as the articles. Finding the 400 closest articles among thousands takes a few milliseconds with an approximate nearest-neighbour index (HNSW). The newest and the trending stories are added, so fresh news always gets a chance.',
  },
  {
    n: '500 → ranked',
    title: 'Careful scoring',
    body: 'A deeper model scores every candidate: how likely are you to click it right now? It looks at which past stories this one resembles (attention over your history), how popular it is in the last hour and day, how old it is, and how much of this topic you read today. Its scores are calibrated, so “8%” really means about 8 in 100.',
  },
  {
    n: '50 → 20',
    title: 'A balanced page',
    body: 'The top 50 are re-ordered so the page is not ten versions of one story: near-duplicates go, no more than three per topic in each block of ten, and a little variety is traded for a little accuracy. Two slots in every ten try out a fresh story the system is unsure about, so new articles can prove themselves.',
  },
  {
    n: 'seconds',
    title: 'Learning as you read',
    body: 'Views, clicks and “not interested” flow back through a stream. Within seconds your features change, so the next page already reflects what you just read. The same feature code runs in training and live, which keeps the model seeing live data exactly as it saw training data.',
  },
];

export function HowItWorks() {
  return (
    <article className="space-y-8">
      <PageTitle kicker="How it works">From thousands of stories to the twenty you see.</PageTitle>
      <p className="text-[17px] leading-relaxed text-ink/90">
        Big platforms recommend in two stages: a fast step that narrows millions of items to a few
        hundred, and a slow, careful step that orders those few hundred. Winnow does the same, in
        about a tenth of a second, on a laptop.
      </p>

      <ol className="relative space-y-4 border-l-2 border-line pl-6">
        {STEPS.map((s, i) => (
          <li key={s.title} className="relative">
            <span
              className="absolute top-5 -left-[33px] size-4 rounded-full border-4 border-paper bg-accent"
              aria-hidden="true"
            />
            <div className="rounded-3xl border border-line bg-card p-5">
              <p className="font-mono text-xs text-accent">
                Step {i + 1} · {s.n}
              </p>
              <h2 className="mt-1 font-serif text-xl">{s.title}</h2>
              <p className="mt-2 text-[15px] leading-relaxed text-muted">{s.body}</p>
            </div>
          </li>
        ))}
      </ol>

      <section className="space-y-3 rounded-3xl bg-accent-soft p-5 text-[15px] leading-relaxed">
        <h2 className="font-serif text-xl text-accent">Where the models learned</h2>
        <p>
          Both models were trained on MIND, a public dataset of 15 million real news impressions
          from Microsoft News. They were tested on a day they never saw, against simpler methods,
          with error bars. Live articles are only recommended, never used for training.
        </p>
        <p>
          <Link to="/results" className="font-medium text-accent underline">
            See the results
          </Link>
          {' · '}
          tap <span className="font-medium">Why this?</span> on any story in your feed to see its
          own path through these steps.
        </p>
      </section>
    </article>
  );
}
