/**
 * @winnow/shared: contracts shared by the API and the web app. zod validates them at the API
 * boundary, and the inferred types are what both sides compile against.
 */
import { z } from 'zod';

export const EVENT_SCHEMA_VERSION = 'v1' as const;

/**
 * The version of the consent text the web app shows. The API refuses a session whose consent
 * names any other version, so changing the text means bumping this.
 */
export const CONSENT_VERSION = '2026-12-v2' as const;

/** Onboarding needs at least this many topics. */
export const MIN_TOPICS = 3;

/** Events the client sends to POST /api/events. Clicks are logged server-side by /r/:id. */
export const ClientEventType = z.enum(['view', 'not_interested', 'return']);
export type ClientEventType = z.infer<typeof ClientEventType>;

/** Every event kind stored in the Postgres `events` table. */
export const EventType = z.enum(['view', 'click', 'not_interested', 'return']);
export type EventType = z.infer<typeof EventType>;

/** Feed modes: the full pipeline, or the non-personalised popularity baseline. */
export const FeedMode = z.enum(['winnow', 'baseline']);
export type FeedMode = z.infer<typeof FeedMode>;

// ------------------------------------------------------------------ requests
export const SessionRequest = z.object({
  consentVersion: z.literal(CONSENT_VERSION),
  ageConfirmed: z.literal(true),
});
export type SessionRequest = z.infer<typeof SessionRequest>;

export const TopicsRequest = z.object({
  topics: z
    .array(z.string().min(1).max(40))
    .min(MIN_TOPICS)
    .max(30)
    .refine((t) => new Set(t).size === t.length, 'topics must be unique'),
});
export type TopicsRequest = z.infer<typeof TopicsRequest>;

/** Seconds away after a click are capped at 30 minutes (the return window). */
export const RETURN_WINDOW_SECONDS = 1800;

export const ClientEvent = z
  .object({
    id: z.uuid(),
    type: ClientEventType,
    articleId: z.number().int().positive(),
    requestId: z.uuid().optional(),
    position: z.number().int().min(0).max(1000).optional(),
    clientAt: z.iso.datetime({ offset: true }).optional(),
    value: z.number().min(0).max(RETURN_WINDOW_SECONDS).optional(),
  })
  .refine((e) => e.type !== 'return' || e.value !== undefined, {
    message: 'a return event needs value (seconds away)',
    path: ['value'],
  });
export type ClientEvent = z.infer<typeof ClientEvent>;

export const EventBatch = z.object({
  v: z.literal(EVENT_SCHEMA_VERSION),
  events: z.array(ClientEvent).min(1).max(100),
});
export type EventBatch = z.infer<typeof EventBatch>;

export const DeviceCodeClaim = z.object({
  code: z
    .string()
    .trim()
    .toUpperCase()
    .regex(/^[A-Z0-9]{8}$/),
});
export type DeviceCodeClaim = z.infer<typeof DeviceCodeClaim>;

// ------------------------------------------------------------------ responses
export interface Topic {
  id: string;
  label: string;
}

export interface Me {
  consentVersion: string | null;
  topics: string[];
  onboarded: boolean;
  isDemo: boolean;
  createdAt: string;
}

export interface FeedCard {
  articleId: number;
  position: number;
  title: string;
  summary: string;
  source: string | null;
  category: string | null;
  publishedAt: string | null;
  /** The click-logging redirect, `/r/:articleId?req=&pos=`. */
  href: string;
  /** Where the candidate came from: ann, fresh, trending, explore, baseline or fallback. */
  candidateSource: string;
  explore: boolean;
}

export interface FeedResponse {
  requestId: string;
  mode: FeedMode;
  page: number;
  fallback: boolean;
  modelVersion: string | null;
  timingsMs: Record<string, number>;
  items: FeedCard[];
}

export interface ApiError {
  error: { code: string; message: string };
}

// ---------------------------------------------------------------------- recsvc contract
// Types generated from recsvc's OpenAPI document (`pnpm gen:types`).
import type { components } from './recsvc.gen.ts';

type RecsvcSchemas = components['schemas'];
export type RecsvcRecommendRequest = RecsvcSchemas['RecommendRequest'];
export type RecsvcRecommendResponse = RecsvcSchemas['RecommendResponse'];
export type RecsvcOnboardResponse = RecsvcSchemas['OnboardResponse'];
/** recsvc's account of how one shown article reached its page. */
export type RecsvcExplanation = RecsvcSchemas['ExplainResponse'];
export type RecsvcHealth = RecsvcSchemas['HealthResponse'];
