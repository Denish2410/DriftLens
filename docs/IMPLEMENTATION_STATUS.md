# Implementation status

Last updated: 2026-11-28. Status values: **done** (implemented and tested),
**partial** (implemented with stated gaps), **not started**.

| Milestone | Status | Notes |
|---|---|---|
| M1 Foundation | done | FastAPI app, validated config, PostgreSQL + Alembic, structured logging, error handling, health/readiness, Dockerfiles (built and import-checked in CI), compose, dev container, CI. The full compose stack has not been run end to end. |
| M2 Auth and registry | done | Registration, login/refresh/logout with token revocation, settings, password change, projects with confirmed deletion, isolation tests, model registry with metadata-only and internal versions, explicit promotion. |
| M3 Dataset studio | done | CSV/JSON upload with limits, versioning, checksums, schema inference/diff, profiling, column roles, demo data; data quality engine. |
| M4 Drift engine | done | 12 two-sample detectors, 3 streaming detectors, correction, voting, history. |
| M5 Performance | done | Classification/regression metrics, windows, subgroups, reference comparison, prediction drift, delayed labels. |
| M19 Label-free estimation | done | Binary accuracy from calibrated confidences: Platt/isotonic calibration on disjoint held-out splits with a training hold-out leakage guard, separate sampling and calibration intervals, shift warnings, windowed estimates, demo validation, API with reportability flags, Estimated performance page. Precision/recall/F1, multiclass and regression estimation not implemented. Commits are local only: the session could not push (see below). |
| M6 Simulation | done | 10 perturbations with label policies, 4 patterns, concept-drift streams, provenance. |
| M7 Experiments | done | Persistent jobs, progress, cancellation, retries for deterministic types, interrupted-run recovery, artifacts, concurrency limits, optional MLflow (untested). |
| M8 Stress testing | done | Real inference, trials, CIs, oracle relabelling. Internal models only. |
| M9 Boundaries and vulnerability maps | done | Crossings, non-monotonic detection, conservative bounds, heatmaps, rankings, cell drill-down, CSV export. |
| M10 Explainability | partial | Permutation importance, grouped SHAP, attribution shift, investigation priorities. SHAP for multiclass not implemented. |
| M11 Detector Arena | done | Known-drift streams, calibration on disjoint seeds, rankings per scenario; measured results documented. |
| M12 Recommendations and incidents | done | Deterministic rules, incident dedup, cooldown, lifecycle, notes, audit. |
| M13 Retraining studio | done | Five algorithms, leakage-safe pipelines, time-aware splits, comparisons, no auto-promotion. Robustness comparison = run the same stress test on both versions. |
| M14 Forecasting | done | Four methods, backtests vs naive, empirical intervals, crossing estimates. |
| M15 SDK and reporting | done | Stdlib SDK with tests and example; idempotent ingestion, label matching, redaction, rate limit; JSON/CSV/HTML reports. PDF via browser print. |
| M16 Frontend | done | All 27 required screens wired to real APIs (the model-versions route shares the model detail page); Vitest unit tests; Playwright E2E passing locally. Route-level code splitting not done. |
| M17 Security and QA | done | Threat review in SECURITY.md; isolation, upload, CSV-injection and artifact-safety tests; dependency audits in CI. |
| M18 Release | done | Documentation complete; CI green on all jobs (Python on PostgreSQL, frontend, Docker image builds); tagged `v0.1.0`. |

## Test results (latest local run)

ML engine 211 passed · backend 48 passed (PostgreSQL 16) · SDK 4 passed · frontend unit
18 passed · Playwright E2E 2 passed.

## Known technical debt

* Ingestion rate limiter is in-process.
* Frontend bundle is a single ~0.9 MB chunk.
* Drift analyses run on uploaded dataset versions; building windows directly from
  ingested prediction events is not implemented.
* No ONNX or other external-model execution adapter.

## Exact next task

Push the label-free estimation commits (blocked in the development session by a 403 on
`git push`), confirm CI is green, then add a label-shift detector for the estimator
(black-box shift estimation from the reference confusion matrix), since executed
validation showed prevalence shift on the fraud demo went unflagged.
