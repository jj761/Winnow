# Product API. Build from the repo root: docker build -f apps/api/Dockerfile .
# Runs the TypeScript source with tsx, the same as `pnpm start`; the same image applies the
# database migrations with `pnpm --filter @winnow/api db:migrate`.
FROM node:22-slim
RUN corepack enable
WORKDIR /app
# Manifests first, so the dependency layer is cached across source edits.
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml tsconfig.base.json ./
COPY apps/api/package.json apps/api/
COPY packages/ts/shared/package.json packages/ts/shared/
RUN pnpm install --frozen-lockfile --filter @winnow/api...
COPY packages/ts/shared packages/ts/shared
COPY apps/api apps/api
COPY config/topics.yaml config/topics.yaml
ENV NODE_ENV=production API_PORT=4000
USER node
EXPOSE 4000
HEALTHCHECK --interval=5s --timeout=3s --start-period=20s --retries=10 \
  CMD node -e "fetch('http://127.0.0.1:4000/api/health').then(r=>process.exit(r.status<500?0:1),()=>process.exit(1))"
CMD ["pnpm", "--filter", "@winnow/api", "start"]
