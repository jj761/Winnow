/** Environment validation. The process refuses to start on a missing or malformed setting. */
import { fileURLToPath } from 'node:url';

import { z } from 'zod';

/** The repository root, so config/ and results/ resolve the same from any working directory. */
export const REPO_ROOT = fileURLToPath(new URL('../../../', import.meta.url));

const Env = z.object({
  NODE_ENV: z.enum(['development', 'test', 'production']).default('development'),
  DATABASE_URL: z.string().min(1),
  REDIS_URL: z.string().min(1),
  RECSVC_URL: z.url().default('http://localhost:8000'),
  RECSVC_TIMEOUT_MS: z.coerce.number().int().positive().default(250),
  API_PORT: z.coerce.number().int().positive().default(4000),
  WEB_ORIGIN: z.url().default('http://localhost:5173'),
  ADMIN_TOKEN: z.string().min(8, 'ADMIN_TOKEN must be at least 8 characters'),
  LOG_LEVEL: z.enum(['fatal', 'error', 'warn', 'info', 'debug', 'silent']).default('info'),
  TRUST_PROXY: z
    .enum(['0', '1'])
    .default('0')
    .transform((v) => v === '1'),
  WINNOW_RESULTS_DIR: z.string().default(`${REPO_ROOT}results/metrics`),
  WINNOW_TOPICS_FILE: z.string().default(`${REPO_ROOT}config/topics.yaml`),
});

export interface Config {
  env: 'development' | 'test' | 'production';
  databaseUrl: string;
  redisUrl: string;
  recsvcUrl: string;
  recsvcTimeoutMs: number;
  port: number;
  webOrigin: string;
  adminToken: string;
  logLevel: string;
  trustProxy: boolean;
  resultsDir: string;
  topicsFile: string;
  /** Feed requests per user per minute. */
  feedPerMinute: number;
  /** Client events per user per minute. */
  eventsPerMinute: number;
  /** Requests per IP per minute, across every route. */
  ipPerMinute: number;
  /** Device-code claims per IP per minute (guards against guessing codes). */
  claimsPerMinute: number;
  /** Items per feed page. */
  pageSize: number;
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const parsed = Env.safeParse(env);
  if (!parsed.success) {
    const issues = parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`);
    throw new Error(`invalid environment:\n  ${issues.join('\n  ')}`);
  }
  const e = parsed.data;
  return {
    env: e.NODE_ENV,
    databaseUrl: e.DATABASE_URL,
    redisUrl: e.REDIS_URL,
    recsvcUrl: e.RECSVC_URL.replace(/\/$/, ''),
    recsvcTimeoutMs: e.RECSVC_TIMEOUT_MS,
    port: e.API_PORT,
    webOrigin: e.WEB_ORIGIN,
    adminToken: e.ADMIN_TOKEN,
    logLevel: e.LOG_LEVEL,
    trustProxy: e.TRUST_PROXY,
    resultsDir: e.WINNOW_RESULTS_DIR,
    topicsFile: e.WINNOW_TOPICS_FILE,
    feedPerMinute: 60,
    eventsPerMinute: 300,
    ipPerMinute: 1200,
    claimsPerMinute: 10,
    pageSize: 20,
  };
}
