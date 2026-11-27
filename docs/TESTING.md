# Testing

## Suites

| Suite | Command | Scope | Latest local result |
|---|---|---|---|
| ML engine | `pytest ml_engine/tests` | every detector vs reference implementations, metrics, calibration and label-free estimation (calibrated / over- / under-confident scores, imbalance, invalid inputs, label shift, concept drift, thresholds, estimated vs measured on demo data), simulation, stress tests, boundaries, vulnerability maps, arena, forecasting, explainability, recommendations | 211 passed |
| Backend | `pytest backend/tests` | auth lifecycle, project isolation, uploads and validation, registry, drift/quality/performance analyses, incidents, experiments end-to-end, ingestion, recovery, calibration profiles (training hold-out guard), estimates from datasets and ingested windows, reportability, unavailable states | 48 passed |
| SDK | `pytest sdk/tests` | batching, exclusion, labels, silent failure | 4 passed |
| Frontend unit | `npm test` (in `frontend/`) | API client (errors, refresh, uploads), UI states, login errors, formatting, ESTIMATED labelling and unavailable estimates | 18 passed |
| Browser E2E | `npx playwright test` (in `frontend/`) | register → demo data → train → stress test → vulnerability map → report; and calibrate → estimate → inspect at 1280, 820 and 390 px widths with a no-horizontal-overflow check | 2 passed |

Run everything Python with `pytest` from the repository root.

## Databases

Backend tests use `DRIFTLENS_TEST_DATABASE_URL` when set (PostgreSQL in CI and in the
dev container) and a temporary SQLite file otherwise. The fixture refuses any URL that
is not SQLite and does not contain `test`, so tests can never touch a real database.
Running against PostgreSQL caught a real bug that SQLite hid: 32-bit unsigned trial
seeds overflow PostgreSQL `INTEGER`; seed columns are now `BIGINT`.

Experiments run synchronously in tests (the dispatcher is monkeypatched to execute
inline) so assertions are deterministic.

## End-to-end

```bash
docker compose up -d postgres
cd backend && alembic upgrade head && uvicorn app.main:app &
cd frontend && npm run dev &
CHROME_PATH=/usr/bin/google-chrome npx playwright test   # or `npx playwright install chromium`
```

The responsive estimation E2E test found a 45 px horizontal overflow at tablet width (grid columns not shrinking), now fixed. The first E2E test found two real UI defects during development, both fixed: checkbox groups
wrapped in a single `<label>` (inaccessible names), and stale model-version lists after
training finished.

## Principles

* Assertions compare against independent references (SciPy, scikit-learn, statsmodels)
  or hand-computed values; none were weakened to pass.
* Statistical tests use fixed seeds; the KS false-positive test checks the empirical
  rate under the null over 200 repetitions.
* Undefined metrics, unavailable labels and missing experiment cells are asserted to be
  reported as such.

## Quality gates in CI

Ruff lint and format, Python tests with coverage against PostgreSQL 16, `pip-audit`,
ESLint, TypeScript, Vitest, production build and `npm audit`.
