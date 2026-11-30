# FastAPI backend + mock tool server image.
#
# BUILD CONTEXT MUST BE THE REPOSITORY ROOT, not deployment/:
#   docker build -f deployment/backend.Dockerfile -t clspec-backend .
#
# Why the whole repo: backend/services/agent_service.py imports this project's
# own modules from the repository root (tools, runtime, spec, sched,
# bench.workloads, trace) and reuses the REAL C4 scheduler rather than
# duplicating it. Copying only backend/ would break those imports.
#
# The same image runs the mock tool server (tools/server.py) - see
# deployment/docker-compose.yml, which starts it as a second service from this
# image with a different command.

FROM python:3.11-slim

# Keep Python output unbuffered so container logs stream in real time, and skip
# writing .pyc files into the image layer.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first so this layer caches independently of source edits.
COPY deployment/requirements-backend.txt /app/deployment/requirements-backend.txt
RUN pip install --no-cache-dir -r /app/deployment/requirements-backend.txt

# Application + the project modules the backend legitimately reuses.
# Research artifacts (bench/results/, analysis/) are excluded via .dockerignore -
# the running application never reads them.
COPY backend/ /app/backend/
COPY tools/ /app/tools/
COPY runtime/ /app/runtime/
COPY spec/ /app/spec/
COPY sched/ /app/sched/
COPY trace/ /app/trace/
COPY bench/workloads.py /app/bench/workloads.py

# `sched` and `trace` intentionally shadow Python stdlib module names; this
# project resolves that with real __init__.py files (copied above) plus the
# repo root being first on sys.path, which WORKDIR=/app provides.

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/trace/results \
    && chown -R appuser:appuser /app
USER appuser

# Documentation only - the published port is decided by compose / the platform.
EXPOSE 8001

# Default command: serve the API. Honour $PORT when the platform injects one
# (many PaaS providers do), otherwise fall back to APP_PORT, otherwise 8001.
# --host 0.0.0.0 is required for the container to be reachable; no --reload
# (that is a development-only flag).
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-${APP_PORT:-8001}}"]
