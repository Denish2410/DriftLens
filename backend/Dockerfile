# DriftLens API / worker image (CPU only).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 driftlens

WORKDIR /app
COPY pyproject.toml README.md ./
COPY ml_engine ./ml_engine
COPY backend ./backend
RUN pip install .

WORKDIR /app/backend
RUN mkdir -p /data/storage && chown -R driftlens:driftlens /data
USER driftlens
ENV DRIFTLENS_STORAGE_DIR=/data/storage

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

# Apply migrations, then serve. Override CMD to run the RQ worker instead.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]
