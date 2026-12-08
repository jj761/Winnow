/**
 * @winnow/shared — contracts shared by the API, the web app and (via generated types) recsvc.
 * M0 holds only the event-schema version and event kinds; M9 adds the full zod schemas and
 * the types generated from recsvc's OpenAPI.
 */
import { z } from 'zod';

export const EVENT_SCHEMA_VERSION = 'v1' as const;

/** Events the client sends to POST /api/events. Clicks are logged server-side by /r/:id. */
export const ClientEventType = z.enum(['view', 'not_interested', 'return']);
export type ClientEventType = z.infer<typeof ClientEventType>;

/** Every event kind stored in the Postgres `events` table. */
export const EventType = z.enum(['view', 'click', 'not_interested', 'return']);
export type EventType = z.infer<typeof EventType>;
