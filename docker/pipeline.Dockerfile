# precursor-pipeline: the image every data-pipeline DAG task runs, one CLI command per container
# (`precursor-ingest …`, `precursor-pipeline bronze|silver|gold|ml …`). Same image locally and on the VM.
#
#   docker build -f docker/pipeline.Dockerfile --build-arg PI_GIT_SHA=$(git rev-parse HEAD) \
#     --build-arg PI_GIT_DIRTY=$(test -z "$(git status --porcelain)" && echo false || echo true) \
#     -t precursor-pipeline:<tag> .
# Base images by tag and digest (L10): rebuilds start from the same bytes; Dependabot proposes digest updates.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

COPY --from=ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PI_PROJECT_ROOT=/app \
    PATH=/app/.venv/bin:$PATH

WORKDIR /app

# LightGBM's wheel links the system OpenMP runtime, which the slim image lacks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first, so a code change does not reinstall them. `pipeline` (ingestion → gold), `ml` (training,
# scoring), `bias` (the bias report) and `agents` (the agents' batch steps: L11's pre-build calls Vertex AI); not
# `ml-extra`.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra pipeline --extra ml --extra bias --extra agents --no-install-project

# The package, plus configs/ (sources, env yamls, column maps): read at runtime from PI_PROJECT_ROOT.
COPY src ./src
COPY configs ./configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra pipeline --extra ml --extra bias --extra agents --no-editable

# Non-root. /app/data is the local object store root (`--env dev`, bind-mounted from the host) and
# /app/logs the per-process JSON logs; on GCP (`--env prod`) data goes to GCS and neither needs a mount.
RUN useradd --create-home --uid 10001 pipeline \
    && mkdir -p /app/data /app/logs \
    && chown pipeline /app/data /app/logs
USER pipeline

ARG PI_GIT_SHA
# Whether the build had uncommitted changes: true or false. CI and CD build clean checkouts and pass false;
# left empty, gold's manifest records git_dirty as unknown (null).
ARG PI_GIT_DIRTY=""
# The build must name its commit: gold's dataset manifest records PI_GIT_SHA and PI_GIT_DIRTY (no .git here).
RUN test -n "$PI_GIT_SHA" || { echo 'build with --build-arg PI_GIT_SHA=$(git rev-parse HEAD)' >&2; exit 1; }
RUN case "$PI_GIT_DIRTY" in true|false|"") ;; *) echo "PI_GIT_DIRTY must be true, false or empty" >&2; exit 1;; esac
ENV PI_GIT_SHA=${PI_GIT_SHA} \
    PI_GIT_DIRTY=${PI_GIT_DIRTY}
# The standard labels, so a pulled or retagged image still says which commit it is (CD checks it before pushing).
LABEL org.opencontainers.image.source=https://github.com/saianish03/Precursor-Intelligence \
      org.opencontainers.image.revision=${PI_GIT_SHA} \
      io.precursor.git-dirty=${PI_GIT_DIRTY}

CMD ["precursor-ingest", "--help"]
