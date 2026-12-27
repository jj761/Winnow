/** Every error leaves the API as `{error: {code, message}}`. */
import type { ErrorRequestHandler, RequestHandler } from 'express';
import { z } from 'zod';

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

export const badRequest = (message: string) => new ApiError(400, 'bad_request', message);
export const notFound = (message = 'not found') => new ApiError(404, 'not_found', message);

/** Parses a request body or query with a zod schema, or throws a 400 listing the problems. */
export function parse<T extends z.ZodType>(schema: T, value: unknown): z.infer<T> {
  const out = schema.safeParse(value);
  if (!out.success) {
    const issues = out.error.issues.map((i) => `${i.path.join('.') || '(body)'}: ${i.message}`);
    throw new ApiError(400, 'invalid_request', issues.join('; '));
  }
  return out.data;
}

export const notFoundHandler: RequestHandler = (_req, _res, next) => {
  next(notFound('no such route'));
};

// Express recognises an error handler by its four parameters, so `_next` must stay.
// eslint-disable-next-line @typescript-eslint/no-unused-vars
export const errorHandler: ErrorRequestHandler = (err: unknown, req, res, _next) => {
  if (err instanceof ApiError) {
    res.status(err.status).json({ error: { code: err.code, message: err.message } });
    return;
  }
  // body-parser errors carry a status (400 bad JSON, 413 too large).
  const status = (err as { status?: unknown }).status;
  if (typeof status === 'number' && status >= 400 && status < 500) {
    const code = status === 413 ? 'payload_too_large' : 'bad_request';
    res.status(status).json({ error: { code, message: (err as Error).message } });
    return;
  }
  req.log.error({ err }, 'unhandled error');
  res.status(500).json({ error: { code: 'internal', message: 'internal error' } });
};
