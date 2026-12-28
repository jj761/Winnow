/**
 * Postgres schema for every Winnow service. The API owns the migrations; the Python services
 * (recsvc, ingest, featurizer) read and write these tables with plain SQL, and a contract test
 * in the Python suite checks that the columns they use exist after `pnpm db:migrate`.
 */
import { sql } from 'drizzle-orm';
import {
  bigint,
  bigserial,
  boolean,
  check,
  customType,
  index,
  integer,
  jsonb,
  pgTable,
  primaryKey,
  real,
  serial,
  text,
  timestamp,
  uuid,
} from 'drizzle-orm/pg-core';

const bytea = customType<{ data: Buffer }>({ dataType: () => 'bytea' });

const ts = (name: string) => timestamp(name, { withTimezone: true });

export const users = pgTable('users', {
  id: uuid('id').primaryKey().defaultRandom(),
  createdAt: ts('created_at').notNull().defaultNow(),
  consentVersion: text('consent_version'),
  consentedAt: ts('consented_at'),
  ageConfirmed: boolean('age_confirmed').notNull().default(false),
  topics: text('topics')
    .array()
    .notNull()
    .default(sql`'{}'::text[]`),
  isDemo: boolean('is_demo').notNull().default(false),
  isAdmin: boolean('is_admin').notNull().default(false),
  deletedAt: ts('deleted_at'),
  // The onboarding pseudo-history recsvc seeded (newest topic first) and the time it used, so
  // the skew check can replay a reader's features exactly.
  seededItems: bigint('seeded_items', { mode: 'number' }).array(),
  seededAt: ts('seeded_at'),
});

export const deviceCodes = pgTable('device_codes', {
  code: text('code').primaryKey(),
  userId: uuid('user_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),
  expiresAt: ts('expires_at').notNull(),
});

export const feeds = pgTable('feeds', {
  id: serial('id').primaryKey(),
  name: text('name').notNull(),
  url: text('url').notNull().unique(),
  topicHint: text('topic_hint'),
  termsUrl: text('terms_url'),
  enabled: boolean('enabled').notNull().default(false),
  topStories: boolean('top_stories').notNull().default(false),
  etag: text('etag'),
  lastModified: text('last_modified'),
  lastOkAt: ts('last_ok_at'),
  lastError: text('last_error'),
  articlesTotal: integer('articles_total').notNull().default(0),
});

export const articles = pgTable(
  'articles',
  {
    id: bigserial('id', { mode: 'number' }).primaryKey(),
    feedId: integer('feed_id').references(() => feeds.id),
    url: text('url').notNull().unique(),
    urlHash: text('url_hash').notNull(),
    title: text('title').notNull(),
    summary: text('summary').notNull().default(''),
    publishedAt: ts('published_at'),
    firstIngestedAt: ts('first_ingested_at').notNull().defaultNow(),
    category: text('category'),
    subcategory: text('subcategory'),
    categoryConf: real('category_conf'),
    dupOf: bigint('dup_of', { mode: 'number' }),
    expiresAt: ts('expires_at').notNull(),
  },
  (t) => [
    index('articles_expires_at_idx').on(t.expiresAt),
    index('articles_url_hash_idx').on(t.urlHash),
  ],
);

export const articleVectors = pgTable('article_vectors', {
  articleId: bigint('article_id', { mode: 'number' })
    .primaryKey()
    .references(() => articles.id, { onDelete: 'cascade' }),
  modelVersion: text('model_version').notNull(),
  itemVec: bytea('item_vec').notNull(), // retrieval item tower, dim x float32
  rankerVec: bytea('ranker_vec').notNull(), // the ranker's item tower, dim x float32
  textEmb: bytea('text_emb').notNull(), // text encoder, 384 x float16
});

export const feedRequests = pgTable(
  'feed_requests',
  {
    id: uuid('id').primaryKey(),
    userId: uuid('user_id')
      .notNull()
      .references(() => users.id, { onDelete: 'cascade' }),
    at: ts('at').notNull().defaultNow(),
    /** recsvc's clock for this page: the "now" its features were computed at. */
    asOf: ts('as_of'),
    /** When the article and category counters behind its features were read (recsvc's cache). */
    countersAsOf: ts('counters_as_of'),
    mode: text('mode').notNull(),
    modelVersion: text('model_version'),
    timings: jsonb('timings'),
    fallback: boolean('fallback').notNull().default(false),
    poolSize: integer('pool_size'),
    nCandidates: integer('n_candidates'),
  },
  (t) => [index('feed_requests_user_at_idx').on(t.userId, t.at)],
);

export const feedItems = pgTable(
  'feed_items',
  {
    requestId: uuid('request_id')
      .notNull()
      .references(() => feedRequests.id, { onDelete: 'cascade' }),
    position: integer('position').notNull(),
    articleId: bigint('article_id', { mode: 'number' })
      .notNull()
      .references(() => articles.id),
    source: text('source').notNull(),
    score: real('score'),
    pClick: real('p_click'),
    explore: boolean('explore').notNull().default(false),
    exploreProb: real('explore_prob'),
    features: jsonb('features'), // sampled feature vectors, for the skew check
  },
  (t) => [
    primaryKey({ columns: [t.requestId, t.position] }),
    index('feed_items_article_idx').on(t.articleId),
  ],
);

export const events = pgTable(
  'events',
  {
    id: uuid('id').primaryKey(), // generated by the client, so retries are idempotent
    userId: uuid('user_id')
      .notNull()
      .references(() => users.id, { onDelete: 'cascade' }),
    requestId: uuid('request_id'),
    articleId: bigint('article_id', { mode: 'number' }),
    type: text('type').notNull(),
    at: ts('at').notNull().defaultNow(),
    clientAt: ts('client_at'),
    value: real('value'),
    position: integer('position'),
  },
  (t) => [
    index('events_user_at_idx').on(t.userId, t.at),
    index('events_request_idx').on(t.requestId),
    check('events_type_check', sql`${t.type} IN ('view', 'click', 'not_interested', 'return')`),
  ],
);

export const modelVersions = pgTable('model_versions', {
  version: text('version').primaryKey(),
  createdAt: ts('created_at').notNull().defaultNow(),
  active: boolean('active').notNull().default(false),
  metrics: jsonb('metrics'),
});

export const skewChecks = pgTable('skew_checks', {
  id: serial('id').primaryKey(),
  at: ts('at').notNull().defaultNow(),
  nValues: integer('n_values').notNull(),
  maxAbsDiff: real('max_abs_diff'),
  passRate: real('pass_rate'),
  ok: boolean('ok').notNull(),
  details: jsonb('details'),
});

/**
 * Views and clicks of readers who deleted their data or reset, counted per article and event
 * time, with no reader id. The Redis article and topic counters keep those events, so the skew
 * check adds these back when it replays the counters. Rows older than two days are dropped,
 * since no counter window looks back that far.
 */
export const deletedEventCounts = pgTable(
  'deleted_event_counts',
  {
    articleId: bigint('article_id', { mode: 'number' }).notNull(),
    type: text('type').notNull(),
    at: ts('at').notNull(),
    n: integer('n').notNull(),
  },
  (t) => [
    primaryKey({ columns: [t.articleId, t.type, t.at] }),
    check('deleted_event_counts_type_check', sql`${t.type} IN ('view', 'click')`),
  ],
);
