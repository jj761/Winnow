/**
 * Fixed-window rate limits held in memory. IP addresses are never stored: an IP key is a
 * salted SHA-256 whose salt is random per process, and every entry expires with its window.
 */
import { createHash, randomBytes } from 'node:crypto';

import type { RequestHandler } from 'express';

import { ApiError } from './errors.js';

interface Window {
  start: number;
  count: number;
}

export class RateLimiter {
  private readonly windows = new Map<string, Window>();
  private readonly salt = randomBytes(16);
  private readonly timer: NodeJS.Timeout;

  constructor(
    private readonly windowMs = 60_000,
    private readonly now: () => number = Date.now,
  ) {
    this.timer = setInterval(() => this.sweep(), windowMs);
    this.timer.unref();
  }

  /** A short opaque key for an IP address. */
  ipKey(ip: string): string {
    return createHash('sha256').update(this.salt).update(ip).digest('base64url').slice(0, 22);
  }

  /** Counts `cost` against `key`; false when that would pass `limit` in this window. */
  take(key: string, limit: number, cost = 1): boolean {
    const t = this.now();
    let w = this.windows.get(key);
    if (w === undefined || t - w.start >= this.windowMs) {
      w = { start: t, count: 0 };
      this.windows.set(key, w);
    }
    if (w.count + cost > limit) return false;
    w.count += cost;
    return true;
  }

  sweep(): void {
    const t = this.now();
    for (const [k, w] of this.windows) {
      if (t - w.start >= this.windowMs) this.windows.delete(k);
    }
  }

  get size(): number {
    return this.windows.size;
  }

  close(): void {
    clearInterval(this.timer);
  }
}

export const tooMany = () => new ApiError(429, 'rate_limited', 'too many requests, slow down');

/** A per-IP limit for every route. */
export function ipLimit(limiter: RateLimiter, scope: string, limit: number): RequestHandler {
  return (req, _res, next) => {
    const key = `${scope}:${limiter.ipKey(req.ip ?? 'unknown')}`;
    next(limiter.take(key, limit) ? undefined : tooMany());
  };
}
