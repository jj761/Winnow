/** The design system, rendered from the same components and tokens the app uses. */
import type { FeedCard } from '@winnow/shared';
import type { ReactNode } from 'react';

import { Bars, Lines } from '../charts/charts.tsx';
import { Trace } from '../components/Explain.tsx';
import { HiddenStory, RiverSkeleton, StoryView } from '../components/Story.tsx';
import { Picked, Topic } from '../components/TopicPicker.tsx';
import { Banner, Button, Icon, PageHead, Stat, Status, Table, Toast } from '../components/ui.tsx';
import type { Explanation } from '../lib/api.ts';

const nothing = () => {};

const COLOURS: Array<[string, string, string, string]> = [
  ['--paper', '#F5F1E8', '#15140F', 'Page'],
  ['--surface', '#FBF9F4', '#1E1C17', 'Panels, fields, selected'],
  ['--ink', '#1A1A1A', '#EDE8DC', 'Text, heavy rules'],
  ['--ink-2', '#5C5A55', '#A8A294', 'Secondary text'],
  ['--rule', '#DDD7CA', '#35322A', 'Hairlines'],
  ['--rule-strong', '#8A857A', '#7D7869', 'Control borders'],
  ['--accent', '#C8371D', '#E2553A', 'Action, selected, key number'],
  ['--warn', '#B7791F', '#D99A3E', 'Warning icon'],
  ['--fail', '#A61B1B', '#E8837A', 'Failure icon'],
  ['--ok', '#3F7D4E', '#74B285', 'OK icon'],
];

const TYPE: Array<[string, string, string]> = [
  ['Title, 36 to 64', 'title', 'A page has one of these'],
  ['Section, 26 to 32', 'section-title', 'Balancing the page'],
  ['Reading, 18', 'prose', 'Long text is set in the serif at a 64-character measure.'],
  ['Interface, 15 to 16', '', 'Buttons, notes and lists are set in the grotesk.'],
  ['Figures, 14', 'num', '4,664 → 500 → 50 → 20, 77.6 ms'],
  ['Label, 12', 'label', 'Food and drink'],
];

const SPACE = [4, 8, 12, 16, 24, 32, 48, 64, 96];

const STORY: FeedCard = {
  articleId: 1,
  position: 0,
  title: 'The city that turned its car parks into reservoirs',
  summary:
    'After three floods in two years, engineers dug under eleven municipal car parks and found room for a winter of rain.',
  source: 'Harbour Ledger',
  category: 'news',
  publishedAt: null,
  href: '/',
  candidateSource: 'ann',
  explore: false,
};

const TRACE: Explanation = {
  funnel: { pool: 4664, candidates: 500, ranked: 500, reranked: 50, shown: 20 },
  source: 'ann',
  retrieval_rank: 260,
  retrieval_cosine: 0.26,
  ranker_rank: 1,
  p_click: 0.42,
  position: 0,
  moved_by_rerank: 0,
  explore: false,
  explore_prob: null,
  because_you_read: [],
  category: 'news',
};

function Spec({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <section className="spec">
      <div>
        <h2 className="section-title">{title}</h2>
        {note && <p className="lede">{note}</p>}
      </div>
      {children}
    </section>
  );
}

function Item({ state, children }: { state: string; children: ReactNode }) {
  return (
    <div className="spec__item">
      <span className="spec__state">{state}</span>
      {children}
    </div>
  );
}

function Swatches({ mode }: { mode: 'light' | 'dark' }) {
  return (
    <div className="mode" data-theme={mode}>
      <h3 className="label">{mode}</h3>
      <ul>
        {COLOURS.map(([name, light, dark, use]) => (
          <li key={name} className="swatch">
            <i style={{ background: `var(${name})` }} />
            <span>
              <span className="num">{name}</span>
              <br />
              {use}
            </span>
            <span className="num">{mode === 'light' ? light : dark}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function DesignSystem() {
  return (
    <article>
      <PageHead title="A newspaper that shows its working.">
        <p className="lede">
          The parts Winnow is built from. Everything here is the live component, so it follows the
          theme switch above and answers the keyboard.
        </p>
      </PageHead>
      <div className="article">
        <Spec title="Why it looks like this">
          <div className="prose">
            <ul>
              <li>
                Stories arrive without pictures, so rank is shown by type size and column width, as
                on a front page. The lead is the ranker's first choice, not an editor's.
              </li>
              <li>
                Two rules do the work of boxes: a heavy one opens a section, a hairline separates
                its parts. Nothing has a shadow.
              </li>
              <li>
                Numbers are always monospaced. When a figure appears in that face, it was measured.
              </li>
              <li>
                Vermilion means one of three things: act here, this is selected, or this is Winnow's
                own number. In charts, everyone else is grey.
              </li>
              <li>
                “Why this?” draws all five stages on one log scale and runs the story's rank through
                them, because that line is the answer to the question.
              </li>
            </ul>
          </div>
        </Spec>

        <Spec
          title="Colour"
          note="Status colours appear only on icons, always beside a word. Dark mode has its own steps."
        >
          <div className="modes">
            <Swatches mode="light" />
            <Swatches mode="dark" />
          </div>
        </Spec>

        <Spec title="Type" note="Source Serif 4, IBM Plex Sans and IBM Plex Mono, served locally.">
          <div className="stack">
            {TYPE.map(([name, cls, sample]) => (
              <div key={name}>
                <p className="spec__state">{name}</p>
                <p
                  className={cls}
                  style={
                    cls.includes('title')
                      ? { fontFamily: 'var(--serif)', fontWeight: 600 }
                      : undefined
                  }
                >
                  {sample}
                </p>
              </div>
            ))}
          </div>
        </Spec>

        <Spec
          title="Space and grid"
          note="Steps of 4 px. Content is 1280 px at most, with margins of 24, 40 and 80 px and a 48 px gutter."
        >
          <ul className="ruler">
            {SPACE.map((n) => (
              <li key={n}>
                <span className="num">{n}</span>
                <i style={{ width: n }} />
              </li>
            ))}
          </ul>
          <div className="cols" aria-hidden="true">
            {Array.from({ length: 12 }, (_, i) => (
              <i key={i} />
            ))}
          </div>
        </Spec>

        <Spec title="Buttons">
          <div className="spec__grid">
            {(['primary', 'quiet', 'destructive'] as const).map((v) => (
              <div key={v} className="stack">
                <h3 className="label">{v}</h3>
                <Item state="Default">
                  <Button variant={v}>Show my feed</Button>
                </Item>
                <Item state="Hover">
                  <Button variant={v} className="is-hover">
                    Show my feed
                  </Button>
                </Item>
                <Item state="Focus">
                  <Button variant={v} className="is-focus">
                    Show my feed
                  </Button>
                </Item>
                <Item state="Pressed">
                  <Button variant={v} className="is-hover is-active">
                    Show my feed
                  </Button>
                </Item>
                <Item state="Disabled">
                  <Button variant={v} disabled>
                    Show my feed
                  </Button>
                </Item>
                <Item state="Loading">
                  <Button variant={v} busy>
                    Show my feed
                  </Button>
                </Item>
              </div>
            ))}
          </div>
        </Spec>

        <Spec title="Navigation and switch">
          <div className="spec__grid">
            <Item state="Link: default, hover, current">
              <div className="nav" style={{ margin: 0 }}>
                <a href="#main">Feed</a>
                <a href="#main" className="is-hover">
                  Results
                </a>
                <a href="#main" aria-current="page">
                  Settings
                </a>
              </div>
            </Item>
            <Item state="Switch: selected and default">
              <div className="switch">
                <button type="button" role="radio" aria-checked="true">
                  For you
                </button>
                <button type="button" role="radio" aria-checked="false">
                  Popular
                </button>
              </div>
            </Item>
            <Item state="Switch: hover and focus on the second">
              <div className="switch">
                <button type="button" role="radio" aria-checked="true">
                  For you
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked="false"
                  className="is-hover is-focus"
                >
                  Popular
                </button>
              </div>
            </Item>
          </div>
        </Spec>

        <Spec title="Topic selector">
          <div className="topics topics--small">
            <Topic label="Default" selected={false} onToggle={nothing} />
            <Topic label="Hover" selected={false} onToggle={nothing} className="is-hover" />
            <Topic label="Focus" selected={false} onToggle={nothing} className="is-focus" />
            <Topic label="Selected" selected onToggle={nothing} />
          </div>
          <Picked n={2} />
        </Spec>

        <Spec
          title="Story"
          note="Three sizes, its hidden state, and the skeleton of a loading page."
        >
          <StoryView item={STORY} size="lead" onExplain={nothing} onHide={nothing} />
          <div className="spec__grid">
            <Item state="Standard, hover">
              <StoryView
                className="is-hover"
                item={STORY}
                size="standard"
                onExplain={nothing}
                onHide={nothing}
              />
            </Item>
            <Item state="Compact, exploration pick">
              <StoryView
                item={{ ...STORY, explore: true }}
                size="compact"
                onExplain={nothing}
                onHide={nothing}
              />
            </Item>
            <Item state="Hidden, can be undone">
              <HiddenStory onUndo={nothing} focus={false} />
            </Item>
          </div>
          <RiverSkeleton n={3} withLead={false} />
        </Spec>

        <Spec
          title="Readout"
          note="The funnel in the “Why this?” panel: a bottom sheet on phones, a side panel from 900 px."
        >
          <div className="mode" style={{ maxWidth: 540, background: 'var(--surface)' }}>
            <Trace e={TRACE} timings={{ candidates: 10.3, ranker: 60.7, rerank: 6.6 }} />
          </div>
        </Spec>

        <Spec title="Messages">
          <div className="spec__grid">
            <Item state="Banner, info">
              <Banner>The recommender is busy. These are the most popular stories.</Banner>
            </Item>
            <Item state="Banner, warning">
              <Banner tone="warn">3 feeds have not answered for two hours.</Banner>
            </Item>
            <Item state="Banner, error">
              <Banner tone="error">Could not load the feed.</Banner>
            </Item>
            <Item state="Status">
              <span className="stack">
                <Status kind="ok">PASS</Status> <Status kind="warn">3 failing</Status>{' '}
                <Status kind="fail">FAIL</Status>
              </span>
            </Item>
            <Item state="Toast with undo">
              <Toast fixed={false} onUndo={nothing}>
                Saved.
              </Toast>
            </Item>
          </div>
        </Spec>

        <Spec title="Fields">
          <div className="spec__grid">
            <div className="field">
              <label htmlFor="ds-a">Default</label>
              <input id="ds-a" />
            </div>
            <div className="field">
              <label htmlFor="ds-b">Focus</label>
              <input id="ds-b" className="is-focus" />
            </div>
            <div className="field">
              <label htmlFor="ds-c">Error</label>
              <input id="ds-c" aria-invalid="true" aria-describedby="ds-c-error" />
              <p id="ds-c-error" className="field__error">
                <Icon name="fail" />
                That code is wrong or has expired.
              </p>
            </div>
          </div>
        </Spec>

        <Spec title="Dialog, rows, figures and table">
          <div className="spec__grid">
            <div className="sheet__body mode" style={{ background: 'var(--surface)' }}>
              <h3 className="dialog-title">Delete all your data?</h3>
              <p>This cannot be undone.</p>
              <div className="dialog-actions">
                <Button variant="quiet">Cancel</Button>
                <Button variant="destructive">Delete</Button>
              </div>
            </div>
            <dl className="rows">
              <div>
                <dt>Retrieval rank</dt>
                <dd className="num">#260</dd>
              </div>
              <div>
                <dt>Ranker rank</dt>
                <dd className="num">#1</dd>
              </div>
            </dl>
            <dl>
              <Stat label="Live articles" value="4,664" />
            </dl>
            <Table
              head={['Model', 'nDCG@10']}
              rows={[
                ['Winnow, live', '0.4763'],
                ['Popularity, live', '0.4041'],
              ]}
            />
          </div>
        </Spec>

        <Spec
          title="Charts"
          note="Winnow is vermilion and drawn solid. Baselines are grey, told apart by a label and a dash."
        >
          <Bars
            rows={[
              { name: 'Popularity, live', value: 0.404, lo: 0.403, hi: 0.405 },
              { name: 'Winnow, live', value: 0.476, lo: 0.475, hi: 0.477, ours: true },
            ]}
            max={0.5}
            ticks={[0, 0.25, 0.5]}
            metric="nDCG@10"
          />
          <Lines
            levels={['0', '1', '3']}
            series={[
              { name: 'Winnow', style: 's1', values: [0.378, 0.4, 0.423] },
              { name: 'Content similarity', style: 's2', values: [0.308, 0.355, 0.38] },
              { name: 'Popularity', style: 's3', values: [0.307, 0.307, 0.307] },
            ]}
            domain={[0.29, 0.44]}
            ticks={[0.3, 0.35, 0.4]}
            xName="Past clicks"
            yName="nDCG@10"
          />
        </Spec>
      </div>
    </article>
  );
}
