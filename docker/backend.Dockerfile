# precursor-api: the FastAPI service (backend/) with the agents, serving the React app (frontend/) from the same
# origin. One Cloud Run service, `precursor-api` (docs/adr/0001-ui-hosting-and-auth.md; AGENTS_PLAN L3, L7).
#
#   docker build -f docker/backend.Dockerfile --build-arg PI_GIT_SHA=$(git rev-parse HEAD) \
#     --build-arg PI_GIT_DIRTY=$(test -z "$(git status --porcelain)" && echo false || echo true) \
#     --build-arg VITE_GOOGLE_CLIENT_ID=<client id> -t precursor-api:<tag> .
#   docker run --rm -p 8080:8080 -e PI_API_OAUTH_CLIENT_ID=<client id> -e PI_API_EMAIL_ALLOWLIST=<emails> \
#     precursor-api:<tag>                                   # then http://localhost:8080/api/v1/health
# The app refuses to start without both PI_API_* variables (backend/README.md); leave PI_API_DOCS unset.
# Base images by tag and digest (L10): rebuilds start from the same bytes; Dependabot proposes digest updates.

# ---- Stage 1: the React app's production build (frontend/dist). Node 24 LTS, as frontend/package.json's engines
# field and CI's frontend job.
FROM node:24.22.3-bookworm-slim@sha256:873f586f3794f52281bd039bf02c048a0be08fde619338f9941bad1eb6b34530 AS frontend

WORKDIR /frontend

# Dependencies first, from the lockfile only, so a source change does not reinstall them.
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm \
    npm ci --no-audit --no-fund

# .dockerignore keeps a laptop's node_modules/ and dist/ out of the context, so this cannot overwrite the install.
COPY frontend/ ./
# The OAuth client ID is not a secret (ADR 0001): Vite inlines it into the bundle at build time. Without it the app
# still builds and serves; only Google sign-in cannot start. `npm run build` = typecheck, then `vite build`.
ARG VITE_GOOGLE_CLIENT_ID=""
RUN npm run build

# ---- Stage 2: the API. Only the `agents` and `api` extras: nothing from `pipeline`, `ml` or `dvc` (no duckdb,
# pandas, pandera or psycopg).
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

COPY --from=ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PI_PROJECT_ROOT=/app \
    PATH=/app/.venv/bin:$PATH \
    PORT=8080

# Cloud Run's front end terminates TLS and sets X-Forwarded-Proto/-For, and only it can reach the container, so
# uvicorn trusts every forwarder. Its default (127.0.0.1) would make the app see http and the proxy's address.
ENV FORWARDED_ALLOW_IPS="*"

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra agents --extra api --no-install-project

# The package, plus configs/ (agents.yaml, prompts): read at runtime from PI_PROJECT_ROOT.
COPY src ./src
COPY configs ./configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra agents --extra api --no-editable

# The web layer (not part of the wheel: it is imported as `backend.app` from /app) and the built app, at the same
# paths as in the repository (frontend/dist under PI_PROJECT_ROOT).
COPY backend ./backend
COPY --from=frontend /frontend/dist ./frontend/dist

# Non-root, and the code stays root-owned (read-only to the service). The service writes nothing locally: the
# cache and the counter are in memory until D1/D3 move them to GCS (backend/README.md, "Before real traffic").
RUN useradd --create-home --uid 10001 api
USER api

ARG PI_GIT_SHA
ARG PI_GIT_DIRTY=""
RUN test -n "$PI_GIT_SHA" || { echo 'build with --build-arg PI_GIT_SHA=$(git rev-parse HEAD)' >&2; exit 1; }
RUN case "$PI_GIT_DIRTY" in true|false|"") ;; *) echo "PI_GIT_DIRTY must be true, false or empty" >&2; exit 1;; esac
ENV PI_GIT_SHA=${PI_GIT_SHA} \
    PI_GIT_DIRTY=${PI_GIT_DIRTY}
LABEL org.opencontainers.image.source=https://github.com/saianish03/Precursor-Intelligence \
      org.opencontainers.image.revision=${PI_GIT_SHA} \
      io.precursor.git-dirty=${PI_GIT_DIRTY}

# Cloud Run sets PORT (8080 unless configured otherwise): `sh -c` reads it at start-up, and `exec` makes uvicorn
# PID 1, so it gets Cloud Run's SIGTERM and shuts down cleanly. backend/app/main.py's `app` is a factory (K1),
# hence --factory.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --factory --host 0.0.0.0 --port \"${PORT:-8080}\""]
