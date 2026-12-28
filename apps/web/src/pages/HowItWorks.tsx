/** The explainer: one request through the pipeline, in plain language. */
import type { ReactNode } from 'react';
import { Link } from 'react-router';

import { Pipeline, type Station } from '../components/Pipeline.tsx';
import { PageHead } from '../components/ui.tsx';

const STATIONS: Station[] = [
  {
    title: 'Ingest',
    count: '~4,500 live',
    body: 'About 180 feeds, read every ten minutes. Copies are set aside.',
  },
  {
    title: 'Retrieval',
    count: '500',
    body: 'The closest to what you read, plus fresh and trending.',
  },
  { title: 'Ranker', count: '500 scored', body: 'One question each: will you open it now?' },
  { title: 'Re-ranker', count: 'top 50', body: 'At most three per topic in every ten.' },
  { title: 'Exploration', count: '2 in every 10', body: 'Slots held for fresh, unproven stories.' },
  { title: 'Feed', count: '20', body: 'Your page, with the working kept for a day.' },
];

function Entry({
  title,
  facts,
  children,
}: {
  title: string;
  facts: string[];
  children: ReactNode;
}) {
  return (
    <section className="entry">
      <div>
        <h2 className="section-title">{title}</h2>
        <p className="entry__facts">
          {facts.map((f) => (
            <span key={f}>{f}</span>
          ))}
        </p>
      </div>
      <div className="prose">{children}</div>
    </section>
  );
}

export function HowItWorks() {
  return (
    <article>
      <PageHead title="From thousands of stories to the twenty you see.">
        <p className="lede">
          Large platforms recommend in two stages: a fast step that cuts a huge pool to a few
          hundred, then a slow, careful step that puts those in order. Winnow does the same in about
          a tenth of a second, on a laptop.
        </p>
      </PageHead>
      <div className="article">
        <Pipeline stations={STATIONS} />

        <Entry title="Finding candidates" facts={['400 by similarity', '50 fresh', '50 trending']}>
          <p>
            Every headline is turned into a list of numbers that captures what it is about. A
            two-tower model turns your recent reading into the same kind of numbers, so “what might
            this reader want?” becomes “which articles are closest?”.
          </p>
          <p>
            An approximate nearest-neighbour index answers that in a few milliseconds. The newest
            and the trending stories are added, so fresh news always gets a chance.
          </p>
        </Entry>

        <Entry title="Scoring each one" facts={['500 candidates', 'one probability each']}>
          <p>
            A deeper model looks at every candidate and predicts how likely you are to click it
            right now. It weighs which of your past stories this one resembles, how popular it is
            this hour and today, how old it is, and how much of this topic you have already read.
          </p>
          <p>
            The scores are calibrated: across many stories marked 8%, about 8 in 100 are opened.
          </p>
        </Entry>

        <Entry
          title="Balancing the page"
          facts={['3 per topic in every 10', '2 trial slots in every 10']}
        >
          <p>
            Left alone, the ranker would show ten versions of one story. The top 50 are re-ordered:
            near-duplicates go, no topic takes more than three places in ten, and a little accuracy
            is traded for variety.
          </p>
          <p>
            Two places in every ten try a fresh story the system is unsure about. Those carry the
            “New to you” tag, and they are how new articles earn their way in.
          </p>
        </Entry>

        <Entry
          title="Learning as you read"
          facts={['views, clicks, “not interested”', 'updated in seconds']}
        >
          <p>
            Each view, click and “not interested” goes into a stream. Within seconds your features
            change, so your next page reflects the story you just opened.
          </p>
          <p>
            The same code computes features in training and in the live app. A separate check
            compares the two and reports any difference.
          </p>
        </Entry>

        <Entry title="Starting from nothing" facts={['3 topics or more', 'then your own reading']}>
          <p>
            A new reader has no history, so the topics you pick stand in for one. Winnow seeds your
            profile with typical stories from those topics, and your own reading takes over as soon
            as there is some. The panel labels these “topic”, so you can tell them from stories you
            opened.
          </p>
        </Entry>

        <Entry
          title="What it keeps about you"
          facts={['one random ID', 'one cookie', 'no third parties']}
        >
          <p>
            Winnow knows a random ID, your topics and what you did with the stories it showed. No
            name, no email, no IP address. You can delete all of it in Settings, and the{' '}
            <Link to="/privacy" className="link">
              privacy notice
            </Link>{' '}
            lists every item.
          </p>
        </Entry>

        <Entry
          title="Where the models learned"
          facts={['MIND, Microsoft News', '376,471 test impressions']}
        >
          <p>
            Both models were trained on MIND, a public dataset of news impressions from Microsoft
            News, and tested on a day they never saw. Live articles are only recommended, never used
            for training.
          </p>
          <p>
            <Link to="/results" className="link">
              See the results
            </Link>
          </p>
        </Entry>
      </div>
    </article>
  );
}
