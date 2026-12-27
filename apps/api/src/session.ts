/**
 * Anonymous sessions. The cookie holds the user's id, a random v4 UUID (122 random bits) made
 * by Postgres; it is httpOnly, SameSite=Lax, and Secure in production. There is no account and
 * no password: whoever holds the cookie is the user, which is why the cookie is never readable
 * by page scripts and is moved between devices only through a one-time device code.
 */
import type { Request, RequestHandler, Response } from 'express';
import type pg from 'pg';

import type { Config } from './config.js';
import { ApiError } from './errors.js';

export const COOKIE = 'winnow_sid';
const MAX_AGE_MS = 180 * 24 * 3600 * 1000;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export interface User {
  id: string;
  consentVersion: string | null;
  topics: string[];
  isDemo: boolean;
  createdAt: Date;
}

export const isUuid = (s: unknown): s is string => typeof s === 'string' && UUID.test(s);

export function setSession(res: Response, config: Config, userId: string): void {
  res.cookie(COOKIE, userId, {
    httpOnly: true,
    sameSite: 'lax',
    secure: config.env === 'production',
    maxAge: MAX_AGE_MS,
    path: '/',
  });
}

export function clearSession(res: Response, config: Config): void {
  res.clearCookie(COOKIE, {
    httpOnly: true,
    sameSite: 'lax',
    secure: config.env === 'production',
    path: '/',
  });
}

export async function findUser(db: pg.Pool, id: string): Promise<User | null> {
  const { rows } = await db.query<{
    id: string;
    consent_version: string | null;
    topics: string[];
    is_demo: boolean;
    created_at: Date;
  }>(
    `SELECT id, consent_version, topics, is_demo, created_at
       FROM users WHERE id = $1 AND deleted_at IS NULL`,
    [id],
  );
  const r = rows[0];
  if (r === undefined) return null;
  return {
    id: r.id,
    consentVersion: r.consent_version,
    topics: r.topics,
    isDemo: r.is_demo,
    createdAt: r.created_at,
  };
}

/** The signed-in user, or null. */
export async function currentUser(req: Request, db: pg.Pool): Promise<User | null> {
  const id: unknown = req.cookies?.[COOKIE];
  return isUuid(id) ? findUser(db, id) : null;
}

/** Puts the user in `res.locals.user`, or answers 401. */
export function requireUser(db: pg.Pool): RequestHandler {
  return async (req, res, next) => {
    const user = await currentUser(req, db);
    if (user === null) throw new ApiError(401, 'no_session', 'no session: accept consent first');
    res.locals['user'] = user;
    next();
  };
}

export const userOf = (res: Response): User => res.locals['user'] as User;
