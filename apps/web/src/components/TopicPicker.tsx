import { MIN_TOPICS } from '@winnow/shared';
import { useQuery } from '@tanstack/react-query';

import { api } from '../lib/api.ts';
import { Chip, Spinner } from './ui.tsx';

export function TopicPicker({
  value,
  onChange,
}: {
  value: string[];
  onChange: (topics: string[]) => void;
}) {
  const topics = useQuery({ queryKey: ['topics'], queryFn: api.topics, staleTime: Infinity });
  if (topics.isPending) return <Spinner label="Loading topics" />;
  if (topics.isError) return <p className="text-danger">Could not load topics.</p>;
  const toggle = (id: string) =>
    onChange(value.includes(id) ? value.filter((t) => t !== id) : [...value, id]);
  return (
    <div>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Topics">
        {topics.data.map((t) => (
          <Chip key={t.id} selected={value.includes(t.id)} onToggle={() => toggle(t.id)}>
            {t.label}
          </Chip>
        ))}
      </div>
      <p className="mt-3 text-sm text-muted" aria-live="polite">
        {value.length < MIN_TOPICS
          ? `Pick ${MIN_TOPICS - value.length} more.`
          : `${value.length} picked.`}
      </p>
    </div>
  );
}
