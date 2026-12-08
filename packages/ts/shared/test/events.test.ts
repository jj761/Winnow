import { describe, expect, it } from 'vitest';
import { ClientEventType, EVENT_SCHEMA_VERSION, EventType } from '../src/index.ts';

describe('event contracts', () => {
  it('pins the schema version', () => {
    expect(EVENT_SCHEMA_VERSION).toBe('v1');
  });

  it('clients cannot send clicks (they are logged by the redirect)', () => {
    expect(ClientEventType.safeParse('click').success).toBe(false);
    expect(EventType.safeParse('click').success).toBe(true);
  });
});
