import { MIN_TOPICS } from '@winnow/shared';
import { useMutation } from '@tanstack/react-query';
import { useState } from 'react';

import { Picked, TopicPicker } from '../components/TopicPicker.tsx';
import { Banner, Button, PageHead } from '../components/ui.tsx';
import { api } from '../lib/api.ts';
import { useSetMe } from '../lib/session.ts';

export function Onboarding() {
  const setMe = useSetMe();
  const [topics, setTopics] = useState<string[]>([]);
  const save = useMutation({ mutationFn: api.onboard, onSuccess: (r) => setMe(r.me) });
  return (
    <div>
      <PageHead title="What do you like to read?">
        <p className="lede">
          Pick at least three. Winnow starts from these, then learns from the stories you open. You
          can change them later in Settings.
        </p>
      </PageHead>
      <TopicPicker value={topics} onChange={setTopics} />
      {save.error && <Banner tone="error">{save.error.message}</Banner>}
      <div className="onboard__foot">
        <Picked n={topics.length} />
        <Button
          disabled={topics.length < MIN_TOPICS}
          busy={save.isPending}
          onClick={() => save.mutate(topics)}
        >
          {save.isPending ? 'Building your feed' : 'Show my feed'}
        </Button>
      </div>
    </div>
  );
}
