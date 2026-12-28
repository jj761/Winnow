/** Where a headline leads in sample mode, in place of a publisher's site. */
import { useParams } from 'react-router';

import { PageHead } from '../components/ui.tsx';
import { STORIES } from './stories.ts';

export function StoryPage() {
  const story = STORIES[Number(useParams()['id']) - 1];
  return (
    <article>
      <PageHead title={story?.title ?? 'No such story'}>
        <p className="lede">
          {story && `A sample story credited to ${story.source}, an outlet made up for this copy. `}
          In the live app this link opens the article on the publisher's own site. Close this tab to
          go back to your feed.
        </p>
      </PageHead>
    </article>
  );
}
