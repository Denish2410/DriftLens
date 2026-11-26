# Entity relationship diagram

All timestamps are timezone-aware UTC. Every entity below `projects` is deleted with its
project (`ON DELETE CASCADE`); references to optional context (model versions, dataset
versions, analyses) use `SET NULL` so history survives deletions. Large binaries
(datasets, model artifacts, experiment results) live in file storage, referenced by key
and SHA-256.

```mermaid
erDiagram
  users ||--o{ projects : owns
  projects ||--o{ api_keys : has
  projects ||--o{ ml_models : contains
  ml_models ||--o{ model_versions : versions
  ml_models |o--o| model_versions : "active_version_id"
  model_versions |o--o{ model_versions : "parent_version_id"
  projects ||--o{ datasets : contains
  datasets ||--o{ dataset_versions : versions
  model_versions }o--o| dataset_versions : "reference dataset"
  projects ||--o{ prediction_events : receives
  projects ||--o{ ground_truth_labels : receives
  model_versions ||--o{ prediction_events : "model_version_id"
  model_versions ||--o{ ground_truth_labels : "model_version_id"
  projects ||--o{ analyses : runs
  analyses ||--o{ drift_results : "per feature x detector"
  analyses ||--o{ performance_metrics : "per metric (x window)"
  analyses ||--o{ data_quality_issues : "per issue"
  projects ||--o{ experiments : runs
  users ||--o{ experiments : launches
  experiments ||--o{ stress_test_results : "per trial"
  experiments ||--o{ vulnerability_findings : "per scenario"
  projects ||--o{ incidents : raises
  incidents ||--o{ incident_events : history
  projects ||--o{ recommendations : produces
  projects ||--o{ reports : stores
  projects ||--o{ audit_events : logs
```

## Key constraints and indexes

| Table | Constraint / index |
|---|---|
| users | unique `email` |
| projects | unique (`owner_id`, `name`) |
| ml_models | unique (`project_id`, `name`) |
| model_versions | unique (`model_id`, `version`) |
| datasets | unique (`project_id`, `name`) |
| dataset_versions | unique (`dataset_id`, `version`); index on `sha256` |
| prediction_events | unique (`model_version_id`, `prediction_id`) for idempotency; index (`model_version_id`, `event_time`) |
| ground_truth_labels | unique (`model_version_id`, `prediction_id`) for label matching |
| drift_results | index (`analysis_id`, `feature`) |
| performance_metrics | index (`model_version_id`, `metric`) |
| experiments | index (`project_id`, `status`) |
| stress_test_results | index (`experiment_id`, `scenario`, `severity`) |
| incidents | index (`project_id`, `fingerprint`) for deduplication |
| audit_events | index (`project_id`, `created_at`) |

Migrations live in `backend/migrations/versions/`; `alembic check` confirms the models
and migration are in sync. The circular `ml_models.active_version_id` foreign key is
added after both tables exist.
