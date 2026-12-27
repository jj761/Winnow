# Web app: the Vite build served by nginx, which also proxies /api and the /r/ click redirect to
# the API, so the browser sees one origin. Build from the repo root:
#   docker build -f apps/web/Dockerfile .
FROM node:22-slim AS build
RUN corepack enable
WORKDIR /app
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml tsconfig.base.json ./
COPY apps/web/package.json apps/web/
COPY packages/ts/shared/package.json packages/ts/shared/
RUN pnpm install --frozen-lockfile --filter @winnow/web...
COPY packages/ts/shared packages/ts/shared
COPY apps/web apps/web
RUN pnpm --filter @winnow/web build

FROM nginx:1.29-alpine
COPY apps/web/docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/apps/web/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=5s --timeout=3s --retries=10 CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1
