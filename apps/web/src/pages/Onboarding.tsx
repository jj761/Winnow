import { MIN_TOPICS } from '@winnow/shared';
import { useMutation } from '@tanstack/react-query';
import { useState } from 'react';

import { TopicPicker } from '../components/TopicPicker.tsx';
import { Button, Notice, PageTitle } from '../components/ui.tsx';
import { api } from '../lib/api.ts';
import { useSetMe } from '../lib/session.ts';

export function Onboarding() {
  const setMe = useSetMe();
  const [topics, setTopics] = useState<string[]>([]);
  const save = useMutation({ mutationFn: api.onboard, onSuccess: (r) => setMe(r.me) });
  return (
    <div className="space-y-6">
      <PageTitle kicker="Step 2 of 2">What do you like to read?</PageTitle>
      <p className="text-[15px] leading-relaxed text-muted">
        Pick at least {MIN_TOPICS}. Winnow starts from these, then learns from what you actually
        open. You can change them later in Settings.
      </p>
      <TopicPicker value={topics} onChange={setTopics} />
      {save.error && <Notice tone="warn">{save.error.message}</Notice>}
      <Button
        className="w-full sm:w-auto"
        disabled={topics.length < MIN_TOPICS || save.isPending}
        onClick={() => save.mutate(topics)}
      >
        {save.isPending ? 'Building your feed…' : 'Show my feed'}
      </Button>
    </div>
  );
}
