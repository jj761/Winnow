import { MIN_TOPICS } from '@winnow/shared';
import { useQuery } from '@tanstack/react-query';

import { api } from '../lib/api.ts';
import { Banner, Icon, Loading } from './ui.tsx';

export function Topic({
  label,
  selected,
  onToggle,
  className = '',
}: {
  label: string;
  selected: boolean;
  onToggle: () => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onToggle}
      className={`topic ${className}`}
    >
      {label}
      <Icon name="check" className="topic__mark" />
    </button>
  );
}

export function TopicPicker({
  value,
  onChange,
  small = false,
}: {
  value: string[];
  onChange: (topics: string[]) => void;
  small?: boolean;
}) {
  const topics = useQuery({ queryKey: ['topics'], queryFn: api.topics, staleTime: Infinity });
  if (topics.isPending) return <Loading label="Loading topics" />;
  if (topics.isError)
    return <Banner tone="error">Could not load the topics. Reload the page.</Banner>;
  const toggle = (id: string) =>
    onChange(value.includes(id) ? value.filter((t) => t !== id) : [...value, id]);
  return (
    <div className={`topics ${small ? 'topics--small' : ''}`} role="group" aria-label="Topics">
      {topics.data.map((t) => (
        <Topic
          key={t.id}
          label={t.label}
          selected={value.includes(t.id)}
          onToggle={() => toggle(t.id)}
        />
      ))}
    </div>
  );
}

/** Three ticks that fill as topics are picked, and the same in words. */
export function Picked({ n }: { n: number }) {
  return (
    <p className="picked" aria-live="polite">
      <span className="picked__ticks" aria-hidden="true">
        {Array.from({ length: MIN_TOPICS }, (_, i) => (
          <i key={i} className={i < n ? 'on' : ''} />
        ))}
      </span>
      {n < MIN_TOPICS ? `Pick ${MIN_TOPICS - n} more` : `${n} picked`}
    </p>
  );
}
