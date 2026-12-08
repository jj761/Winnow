import express, { type Express } from 'express';

/**
 * Builds the Express app without listening, so tests can drive it with supertest.
 * M0 scaffold: only a liveness route. The full API arrives in M9.
 */
export function createApp(): Express {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '100kb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', service: 'winnow-api' });
  });

  return app;
}
