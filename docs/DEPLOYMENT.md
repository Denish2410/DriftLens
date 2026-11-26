# Deployment

DriftLens runs locally without paid services. It has not been deployed publicly.

## Environment variables

See `.env.example`. Required: `DRIFTLENS_SECRET_KEY` (≥ 32 characters, not the
placeholder). Common: `DRIFTLENS_DATABASE_URL`, `DRIFTLENS_REDIS_URL`,
`DRIFTLENS_JOB_BACKEND` (`thread` | `rq`), `DRIFTLENS_STORAGE_DIR`,
`DRIFTLENS_MAX_UPLOAD_MB`, `DRIFTLENS_CORS_ORIGINS`, `DRIFTLENS_MLFLOW_TRACKING_URI`
(optional). Frontend build: `VITE_API_URL`.

## Docker Compose

```bash
cp .env.example .env    # set DRIFTLENS_SECRET_KEY
docker compose up --build
```

Services: `postgres` (16), `redis` (7), `api` (runs `alembic upgrade head` then
uvicorn, non-root, health-checked), `worker` (`rq worker driftlens`, CPU/memory limited),
`frontend` (static build served by nginx with security headers).

## Manual setup

```bash
pip install -e ".[dev]"            # add ".[tracking]" for MLflow
cd backend
alembic upgrade head               # migrations
uvicorn app.main:app --host 0.0.0.0 --port 8000
rq worker driftlens --url "$DRIFTLENS_REDIS_URL"   # when DRIFTLENS_JOB_BACKEND=rq
cd ../frontend && npm ci && VITE_API_URL=https://api.example.com/api/v1 npm run build
```

## Demo data and models

* Demo datasets: UI **Dataset studio → Generate demo data**, or
  `POST /projects/{id}/datasets/demo?demo=customer_churn&rows=5000&seed=0`.
* Demo models: **Retraining studio** on a demo dataset, or `POST /projects/{id}/retraining`.
* Engine benchmarks: `python scripts/run_benchmarks.py`.

## Production notes

* Put the API behind TLS; restrict `DRIFTLENS_CORS_ORIGINS` to the UI origin.
* Use the `rq` backend with dedicated workers for heavy experiments; size `worker`
  memory for the largest dataset you allow.
* Back up PostgreSQL and the storage volume together (metadata references files).
* Move the ingestion rate limiter to Redis before running several API replicas.
