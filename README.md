# DriftLens

**Detect drift. Discover weaknesses. Prevent model failures.**

DriftLens is an open-source AI/ML reliability workbench. It monitors models and data,
detects distribution shift with statistically sound methods, stress-tests models under
controlled perturbations, maps where they break, and turns findings into evidence-based
recommendations. Every number it shows comes from an executed computation. Missing labels,
undefined metrics and unmeasured experiments are shown as missing, never estimated.

> The name "DriftLens" is a working title (several unrelated projects use similar names);
> it is configurable via `DRIFTLENS_APP_NAME`.

## What it does

| Area | Implemented |
|---|---|
| Drift detection | KS, PSI, Wasserstein, Jensen-Shannon, Hellinger (numerical); chi-square with Cochran's rule, JS, total variation, unseen categories (categorical); PCA reconstruction, MMD permutation test, classifier two-sample test (multivariate); ADWIN, Page-Hinkley, DDM (streaming). Benjamini-Hochberg / Bonferroni correction, effect sizes kept separate from p-values. |
| Performance | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, log loss, Brier, calibration error, confusion matrix; MAE, MSE, RMSE, R², MAPE (only when defined). Windowed, subgroup and reference comparisons; delayed labels. |
| Label-free estimation | Estimated accuracy for binary classifiers from probabilities calibrated on held-out reference data (Platt / isotonic), with sampling interval and calibration allowance reported separately, shift warnings, and explicit ESTIMATED / unavailable labelling. Validated against measured accuracy on the demo datasets ([method and results](docs/PERFORMANCE_ESTIMATION.md)). |
| Data quality | Schema inference and diff, missing/infinite/out-of-range values, outliers, unseen categories, constant features, duplicates, freshness, categorised as pipeline failure vs degradation. |
| Simulation lab | 10 label-aware perturbations, sudden/gradual/incremental/recurring schedules, genuine concept-drift streams (SEA, rotating hyperplane, fraud tactic switch). |
| Stress testing | Severity sweeps with repeated trials and real inference, CI per cell, oracle relabelling when perturbations invalidate labels. |
| Failure boundaries & vulnerability maps | Boundary intervals, multiple/non-monotonic crossings, conservative CI bounds; heatmaps of measured cells with per-cell trial drill-down. |
| Explainability | Permutation importance, SHAP (grouped back to original features, additivity-checked), attribution shift, investigation priorities with evidence. |
| Detector Arena | Detection rate, false-alarm rate, delay, runtime, memory on streams with known drift; disjoint tuning/evaluation seeds. |
| Forecasting | Naive, moving average, exponential smoothing, damped Holt; rolling-origin backtests and empirical intervals. |
| Operations | Deduplicated incidents with lifecycle, cooldowns and audit trail; deterministic recommendation rules; JSON / formula-safe CSV / printable HTML reports; Python SDK with fail-safe ingestion. |

## Architecture

```mermaid
flowchart TB
  UI[React + TypeScript UI] -->|REST /api/v1| API[FastAPI]
  SDK[Python SDK] -->|X-API-Key| API
  API --> SVC[Application services]
  SVC --> ENG[ml_engine: drift, quality, performance,<br/>simulation, stress, explainability, arena, forecasting]
  SVC --> DB[(PostgreSQL)]
  SVC --> Q[Job queue: thread pool or RQ/Redis]
  Q --> W[Worker] --> ENG
  W --> DB
  W --> FS[(File storage: datasets, artifacts)]
  W -.optional.-> MLF[MLflow]
```

A modular monolith: `ml_engine/` is a pure Python library with no web or database
imports; `backend/` exposes it through FastAPI with PostgreSQL persistence and background
jobs; `frontend/` is a Vite + React client. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

### Docker Compose

```bash
cp .env.example .env            # set DRIFTLENS_SECRET_KEY to a long random value
docker compose up --build
# UI: http://localhost:5173   API docs: http://localhost:8000/api/v1/docs
```

### Local development (or GitHub Codespaces)

The repository includes a dev container (`.devcontainer/`) that installs Python 3.12,
Node 22 and starts PostgreSQL and Redis.

```bash
pip install -e ".[dev]"
docker compose up -d postgres redis
export DRIFTLENS_SECRET_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
cd backend && alembic upgrade head && uvicorn app.main:app --reload     # API on :8000
cd frontend && npm ci && npm run dev                                     # UI on :5173
```

Background jobs run in an in-process thread pool by default; set
`DRIFTLENS_JOB_BACKEND=rq` and run `rq worker driftlens` for separate workers.

### Try the demo

1. Register, create a project, open **Dataset studio** and generate the *customer churn* demo.
2. **Model registry**: register a binary classifier. **Retraining**: train version `v1`.
3. **Stress testing**: sweep `gaussian_noise` and `mean_shift` over severities; open the
   experiment to see robustness curves and failure boundaries, then the **Vulnerabilities** map.
4. **Simulation lab**: create a drifted copy, then compare it in the **Drift explorer**.

## Measured results (this repository, CPU only)

Measured with `python scripts/run_benchmarks.py` on a 2-vCPU Linux x86-64 container,
Python 3.13 (not a MacBook; re-run the script on your hardware):

| Workload | Time |
|---|---|
| Drift analysis, 10,000 × 10 numerical features (KS + PSI + Wasserstein + PCA) | 0.10 s |
| Drift analysis, 100,000 × 10 | 0.98 s |
| Stress test, 3 scenarios × 5 severities × 3 trials on 1,250 rows (random forest) | 3.0 s |

Detector Arena results and their caveats are in [docs/DETECTOR_BENCHMARKS.md](docs/DETECTOR_BENCHMARKS.md).

## Quality gates

| Suite | Result (latest local run) |
|---|---|
| ML engine unit tests (`ml_engine/tests`) | 211 passed |
| Backend API/integration tests on PostgreSQL 16 (`backend/tests`) | 48 passed |
| SDK tests (`sdk/tests`) | 4 passed |
| Frontend unit tests (Vitest) | 18 passed |
| Browser end-to-end workflows (Playwright, real API + PostgreSQL) | 2 passed |

CI (GitHub Actions) runs Ruff, the Python suites against PostgreSQL, ESLint, TypeScript,
Vitest, the production build and dependency audits. See [docs/TESTING.md](docs/TESTING.md).

## Documentation

[Project overview](docs/PROJECT_OVERVIEW.md) · [Architecture](docs/ARCHITECTURE.md) ·
[ER diagram](docs/ER_DIAGRAM.md) · [API reference](docs/API_REFERENCE.md) ·
[Drift theory](docs/DRIFT_THEORY.md) · [Performance estimation](docs/PERFORMANCE_ESTIMATION.md) · [Statistical methods](docs/STATISTICAL_METHODS.md) ·
[Model registry](docs/MODEL_REGISTRY.md) · [Stress testing](docs/STRESS_TESTING.md) ·
[Failure boundaries](docs/FAILURE_BOUNDARIES.md) · [Explainability](docs/EXPLAINABILITY.md) ·
[Detector benchmarks](docs/DETECTOR_BENCHMARKS.md) · [Dataset card](docs/DATASET_CARD.md) ·
[Model card](docs/MODEL_CARD.md) · [Experiment methodology](docs/EXPERIMENT_METHODOLOGY.md) ·
[Security](docs/SECURITY.md) · [Testing](docs/TESTING.md) · [Deployment](docs/DEPLOYMENT.md) ·
[Limitations](docs/LIMITATIONS.md) · [Competitive analysis](docs/COMPETITIVE_ANALYSIS.md) ·
[Implementation status](docs/IMPLEMENTATION_STATUS.md)

## License

MIT - see [LICENSE](LICENSE).
