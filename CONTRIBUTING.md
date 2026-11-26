# Contributing

## Setup

```bash
pip install -e ".[dev]"
docker compose up -d postgres redis
cd frontend && npm ci
```

## Before pushing

```bash
ruff check . && ruff format --check .
DRIFTLENS_TEST_DATABASE_URL=postgresql+psycopg://driftlens:driftlens@localhost:5432/driftlens_test pytest
cd frontend && npm run lint && npm run typecheck && npm test && npm run build
```

## Conventions

* Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `perf:`,
  `build:`, `ci:`, `chore:`, `security:`), one meaningful file per commit where possible.
* `ml_engine` must not import from `backend`.
* New detectors implement `BaseDetector`, register in `drift/registry.py`, never invent
  p-values for distances, and ship tests against a reference implementation.
* Never fabricate metrics: undefined or unavailable values are `None` with a reason.
* Schema changes need an Alembic migration; `alembic check` must pass.
* Tests must not touch non-test databases and must not weaken assertions to pass.
