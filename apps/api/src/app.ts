import cookieParser from 'cookie-parser';
import cors from 'cors';
import express, { type Express } from 'express';
import helmet from 'helmet';
import { pino } from 'pino';
import { pinoHttp } from 'pino-http';

import type { Deps } from './deps.js';
import { errorHandler, notFoundHandler } from './errors.js';
import { ipLimit } from './ratelimit.js';
import { activityRoutes, redirectRoutes } from './routes/activity.js';
import { feedRoutes, TrendingCache } from './routes/feed.js';
import { opsRoutes } from './routes/ops.js';
import { userRoutes } from './routes/users.js';

/** Builds the Express app without listening, so tests can drive it with supertest. */
export function createApp(deps: Deps): Express {
  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', deps.config.trustProxy);

  // Request logs never carry IP addresses, cookies or other headers (see docs/PRIVACY.md).
  const logger = pino({ level: deps.config.logLevel });
  app.use(
    pinoHttp({
      logger,
      serializers: {
        req: (req: { method: string; url: string }) => ({
          method: req.method,
          url: req.url.replace(/\?.*$/, ''),
        }),
        res: (res: { statusCode: number }) => ({ statusCode: res.statusCode }),
      },
    }),
  );
  app.use(helmet());
  app.use(cors({ origin: deps.config.webOrigin, credentials: true }));
  app.use(express.json({ limit: '100kb' }));
  app.use(cookieParser());
  app.use(ipLimit(deps.limiter, 'ip', deps.config.ipPerMinute));

  const api = express.Router();
  api.use(opsRoutes(deps));
  api.use(userRoutes(deps));
  api.use(feedRoutes(deps, new TrendingCache(deps)));
  api.use(activityRoutes(deps));
  app.use('/api', api);
  app.use(redirectRoutes(deps));

  app.use(notFoundHandler);
  app.use(errorHandler);
  return app;
}
