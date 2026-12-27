/**
 * Recording user events: Postgres first (idempotent on the event id), then the Redis Stream the
 * featurizer reads. Delivery to the stream is at least once: a retried batch is streamed again,
 * using the rows stored for this user, and the featurizer skips event ids it already applied.
 */
import type { EventType } from '@winnow/shared';

import type { Deps } from './deps.js';
import { STREAM, STREAM_MAXLEN } from './userdata.js';

export interface EventRow {
  id: string;
  type: EventType;
  articleId: number | null;
  requestId: string | null;
  position: number | null;
  clientAt: string | null;
  value: number | null;
}

interface Stored {
  id: string;
  type: string;
  article_id: string | null;
  at: Date;
}

export interface Recorded {
  accepted: number;
  duplicates: number;
}

export async function recordEvents(
  deps: Deps,
  userId: string,
  rows: EventRow[],
): Promise<Recorded> {
  if (rows.length === 0) return { accepted: 0, duplicates: 0 };
  const cols = 8;
  const values: unknown[] = [];
  const tuples = rows.map((r, i) => {
    values.push(r.id, userId, r.requestId, r.articleId, r.type, r.clientAt, r.value, r.position);
    const p = Array.from({ length: cols }, (_, j) => `$${i * cols + j + 1}`);
    return `(${p.join(', ')}, now())`;
  });
  const inserted = await deps.db.query<Stored>(
    `INSERT INTO events (id, user_id, request_id, article_id, type, client_at, value, position, at)
     VALUES ${tuples.join(', ')}
     ON CONFLICT (id) DO NOTHING
     RETURNING id, type, article_id, at`,
    values,
  );
  const insertedIds = new Set(inserted.rows.map((r) => r.id));
  const retried = rows.filter((r) => !insertedIds.has(r.id)).map((r) => r.id);
  let again: Stored[] = [];
  if (retried.length > 0) {
    // Only this user's own stored events are streamed again; an id that belongs to someone
    // else is dropped.
    const res = await deps.db.query<Stored>(
      `SELECT id, type, article_id, at FROM events WHERE id = ANY($1::uuid[]) AND user_id = $2`,
      [retried, userId],
    );
    again = res.rows;
  }
  await streamEvents(deps, userId, [...inserted.rows, ...again]);
  return { accepted: inserted.rows.length, duplicates: rows.length - inserted.rows.length };
}

async function streamEvents(deps: Deps, userId: string, rows: Stored[]): Promise<void> {
  if (rows.length === 0) return;
  const multi = deps.redis.multi();
  for (const r of rows) {
    multi.xAdd(
      STREAM,
      '*',
      {
        id: r.id,
        type: r.type,
        user_id: userId,
        article_id: r.article_id ?? '',
        at: String(r.at.getTime() / 1000),
      },
      { TRIM: { strategy: 'MAXLEN', strategyModifier: '~', threshold: STREAM_MAXLEN } },
    );
  }
  await multi.exec();
}
