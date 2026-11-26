# Project overview

DriftLens answers ten questions about a deployed model, each backed by a concrete module:

| Question | Where it is answered |
|---|---|
| Is my model healthy? | Overview dashboard: unresolved incidents per model, latest analyses and stress tests. |
| Has incoming data changed? | Drift explorer (univariate + multivariate detectors with corrected p-values). |
| Are predictions becoming unreliable? | Prediction drift and confidence monitoring; low-confidence rates. |
| Which features are associated with degradation? | Investigation priorities combining drift, importance, quality issues and stress sensitivity. |
| Under what conditions could it fail? | Stress testing lab and vulnerability maps. |
| How much shift can it tolerate? | Failure boundary intervals per scenario. |
| Which detector works best here? | Detector Arena on streams with known drift. |
| Is retraining necessary? | Recommendation rules require *measured* degradation plus drift in important features. |
| What should an engineer do? | Evidence-based recommendations with assumptions and limitations. |
| Did the fix help? | Retraining studio comparisons on identical held-out data and identical stress scenarios. |

## Design principles

1. **Measured, not invented.** Metrics need labels; distances have no p-values; missing
   experiment cells stay missing.
2. **Separation of concerns.** Data drift, prediction drift, data-quality failures and
   performance degradation are separate signals with separate incident types.
3. **Reproducibility.** Seeds everywhere, checksums for every dataset and artifact,
   immutable versions, recorded configuration and environment.
4. **Safety.** No execution of uploaded code or models; no automatic promotion or retraining.

## Repository map

```
ml_engine/   drift, performance, quality, simulation, stress_testing, vulnerability,
             explainability, forecasting, benchmarking, recommendations, models,
             preprocessing, datasets, reporting, tests
backend/     FastAPI app (api, core, models, schemas, repositories, services, workers),
             Alembic migrations, tests
frontend/    React + TypeScript + Vite + Tailwind client, Vitest and Playwright tests
sdk/         stdlib-only Python client and example
scripts/     benchmark runner
docs/        this documentation
```
