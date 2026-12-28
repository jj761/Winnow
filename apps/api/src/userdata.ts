/**
 * Where one user's data lives in Redis, and how to remove it. Used by "Delete my data" and by
 * the demo "Reset me". Aggregate counters (per article, per category) carry no user id and stay.
 */
import type pg from 'pg';

import type { Redis } from './deps.js';

export const STREAM = 'events';
/** The featurizer applies the stream long before this many entries pile up. */
export const STREAM_MAXLEN = 200_000;
/** Ids already shown in this browsing session, passed to recsvc as exclude_ids. */
export const shownKey = (uid: string) => `api:shown:${uid}`;
export const SHOWN_TTL_SECONDS = 6 * 3600;
export const SHOWN_MAX = 1000;
/** How long the featurizer keeps a viewed or clicked article in u:{uid}:seen. */
export const SEEN_SECONDS = 24 * 3600;

const USER_KEYS = ['meta', 'hist', 'aff', 'seen', 'hidden'] as const;
const USER_COUNTERS = ['uc_view', 'uc_click', 'uc_ni'] as const;

/** Deletes the user's feature state, serving filters, shown list and explanations. */
export async function wipeUserState(
  redis: Redis,
  uid: string,
  requestIds: string[],
): Promise<number> {
  const keys = [...USER_KEYS.map((k) => `u:${uid}:${k}`), shownKey(uid)];
  keys.push(...requestIds.map((r) => `explain:${r}`));
  let removed = 0;
  for (const ns of USER_COUNTERS) {
    const prefix = `cnt:${ns}:`;
    for await (const batch of redis.scanIterator({ MATCH: `${prefix}${uid}:*`, COUNT: 1000 })) {
      if (batch.length === 0) continue;
      keys.push(...batch);
      // act:{ns} indexes active counters by member "{uid}:{cat}".
      removed += await redis.zRem(
        `act:${ns}`,
        batch.map((k) => k.slice(prefix.length)),
      );
    }
  }
  for (let i = 0; i < keys.length; i += 500) {
    removed += await redis.del(keys.slice(i, i + 500));
  }
  return removed;
}

/** Removes the user's entries from the events stream (it is capped, so this scan is bounded). */
export async function purgeStreamEntries(redis: Redis, uid: string): Promise<number> {
  let start = '-';
  let removed = 0;
  for (;;) {
    const page = (await redis.xRange(STREAM, start, '+', { COUNT: 1000 })) ?? [];
    if (page.length === 0) break;
    const mine = page.filter((e) => e.message['user_id'] === uid).map((e) => e.id);
    if (mine.length > 0) removed += await redis.xDel(STREAM, mine);
    const last = page[page.length - 1];
    if (last === undefined || page.length < 1000) break;
    start = `(${last.id}`;
  }
  return removed;
}

/**
 * Before a user's events are deleted: add their views and clicks to `deleted_event_counts`,
 * counted per article and event time, without the user id. The Redis article and topic counters
 * keep those events (they are totals with no user id), so the skew check adds these back when it
 * replays the counters from Postgres. Rows older than two days go, as no counter window looks
 * back that far. Call it in the same transaction as the delete.
 */
export async function keepAnonymousCounts(client: pg.PoolClient, uid: string): Promise<void> {
  await client.query(
    `INSERT INTO deleted_event_counts (article_id, type, at, n)
     SELECT article_id, type, at, count(*)::int
       FROM events
      WHERE user_id = $1 AND type IN ('view', 'click') AND article_id IS NOT NULL
      GROUP BY 1, 2, 3
     ON CONFLICT (article_id, type, at) DO UPDATE SET n = deleted_event_counts.n + excluded.n`,
    [uid],
  );
  await client.query(`DELETE FROM deleted_event_counts WHERE at < now() - interval '2 days'`);
}
