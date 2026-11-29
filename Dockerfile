# syntax=docker/dockerfile:1
#
# medmcp-stats — stack packaged as a fixed-environment MCP stdio server.
# Derives from the shared `medmcp-base` image (built in the medmcp core repo:
# `just docker-base`). CPU stacks just use it; GPU stacks request the GPU in their
# stacks.d manifest (`--device nvidia.com/gpu=all`, CDI). Add any system packages
# or baked model weights your tools need before `uv sync`.
ARG BASE_IMAGE=medmcp-base:dev
FROM ${BASE_IMAGE} AS runtime

# Stack metadata for one-click install/discovery (read via `docker inspect`, never
# by executing the image). Keep name/skills_path in sync with the package; set
# "gpu": true for GPU stacks (the core then launches with --device nvidia.com/gpu=all).
LABEL org.medmcp.stack='{"name": "medmcp-stats", "gpu": false, "tool_timeout_sec": 1800, "skills_path": "/app/src/medmcp_stats/skills"}'

# What this image is: the stack version (pyproject's, passed in by the image workflow)
# and the commit it was built from, as the standard OCI labels. A local build without
# the build args says so instead of claiming a version.
ARG STACK_VERSION=0.0.0+local
ARG VCS_REF=unknown
LABEL org.opencontainers.image.version="${STACK_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/medmcp/medmcp-stats"

WORKDIR /app

# Journals ask for Arial/Helvetica or Times. Liberation Sans/Serif are metrically
# identical open replacements; without them matplotlib falls back to DejaVu Sans.
RUN apt-get update && \
    apt-get install -y --no-install-recommends fonts-liberation2 && \
    rm -rf /var/lib/apt/lists/*

# Frozen install from the committed lock (build-time network; runtime offline).
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

ENV PATH=/app/.venv/bin:$PATH \
    UV_NO_SYNC=1 \
    MPLCONFIGDIR=/app/.matplotlib

# Build matplotlib's font cache now: the core starts a fresh container per session
# (--rm), and scanning fonts on every start would eat into the startup budget.
# The core runs the stack as the host user, not root: keep the cache readable and writable
# for any user, or matplotlib warns and rebuilds it in /tmp on every start.
RUN python -c "import matplotlib.font_manager as fm; fm.findfont('Liberation Sans', fallback_to_default=False)" \
 && chmod -R a+rwX /app/.matplotlib

# stdio MCP server. tini reaps the process and forwards signals; stdio passes through.
ENTRYPOINT ["tini", "--", "medmcp-stats"]
