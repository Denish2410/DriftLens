# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Label-free accuracy estimation for calibrated binary classifiers: Platt / isotonic
  calibration fitted and validated on disjoint held-out reference data, separate sampling
  and calibration-allowance intervals, label- and score-shift warnings, windowed
  estimates, demo validation against measured accuracy, API endpoints with reportability
  flags, and an Estimated performance page.

### Fixed

- Tablet-width horizontal overflow on the estimation page (found by the responsive E2E test).

## [0.1.0] - 2026-11-27

### Added

- ML engine: 12 two-sample drift detectors (numerical, categorical, multivariate), 3
  streaming detectors, Bonferroni/Benjamini-Hochberg correction and dataset-level analysis.
- Performance metrics with explicit undefined cases, windowed/subgroup/reference
  evaluation and prediction drift monitoring.
- Data quality engine with schema inference, profiling and categorised issues.
- Synthetic churn, house-price and fraud datasets with ground-truth oracles.
- Simulation lab: 10 label-aware perturbations, 4 temporal patterns, concept-drift streams.
- Stress testing with real inference, failure boundaries and vulnerability maps.
- Permutation importance, grouped SHAP, attribution shift and investigation priorities.
- Detector Arena, drift-metric forecasting and deterministic recommendation rules.
- FastAPI backend with JWT auth, project isolation, model registry, dataset studio,
  analyses, persistent experiments, incidents, ingestion and reports; Alembic migration.
- React + TypeScript frontend covering every module; Vitest and Playwright tests.
- Python SDK, Docker images, Compose stack, dev container and GitHub Actions CI.
- Documentation of methods, measured benchmarks, security and limitations.

### Fixed during development

- PSI binning for constant reference columns.
- Duplicate CSV headers silently renamed by pandas.
- Stress-test seeds overflowing PostgreSQL `INTEGER` (now `BIGINT`).
- Error logs serialising frame locals that could contain bearer tokens.
- Inaccessible checkbox groups and stale version lists in the UI (found by the E2E test).
