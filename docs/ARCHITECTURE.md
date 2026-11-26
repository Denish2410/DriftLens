# Architecture

DriftLens is a **modular monolith** with three deployable parts and one library:

| Part | Path | Responsibility |
|---|---|---|
| ML reliability engine | `ml_engine/` | Pure Python: statistics, metrics, simulation, stress testing, explainability, benchmarking, forecasting, recommendations. No web or DB imports. |
| API | `backend/app/` | FastAPI routes, auth, validation, persistence, incidents, reports. |
| Worker | `backend/app/workers/` | Executes long-running experiments (thread pool locally, RQ/Redis in compose). |
| UI | `frontend/` | React + TypeScript client using only the public REST API. |
| SDK | `sdk/` | Stdlib-only client for prediction and label ingestion. |

## Layering

```mermaid
flowchart LR
  subgraph API[backend/app]
    R[api/v1 routes] --> D[api/deps: auth, ownership]
    R --> S[services]
    S --> RP[repositories: project-scoped lookups]
    S --> M[models: SQLAlchemy ORM]
    S --> W[workers: runner + handlers]
  end
  S --> E[ml_engine]
  W --> E
  M --> PG[(PostgreSQL)]
  S --> FS[(storage dir)]
```

* **Routes** validate input (Pydantic schemas) and enforce ownership through
  `owned_project`. They never contain statistics.
* **Services** orchestrate: load dataset versions, call the engine, persist normalised
  results, raise incidents and recommendations.
* **Repositories** look every entity up *through its project*, so an id from another
  project behaves exactly like a missing one (404, no existence leak).
* **Engine** functions are deterministic given their seed and return plain dicts /
  dataclasses that the services store.

## Request flow: drift analysis

```mermaid
sequenceDiagram
  participant UI
  participant API
  participant Engine
  participant DB
  UI->>API: POST /projects/{id}/drift
  API->>DB: load dataset versions (scoped to project)
  API->>API: read files, verify SHA-256
  API->>Engine: analyze_drift(ref, cur, config)
  Engine-->>API: per-feature results + corrected p-values
  API->>DB: Analysis + DriftResult rows
  API->>DB: Incident (deduplicated) + Recommendations
  API-->>UI: analysis JSON
```

## Background jobs

```mermaid
stateDiagram-v2
  [*] --> queued
  queued --> running: worker picks up
  queued --> cancelled: cancel before start
  running --> completed
  running --> failed: error / interrupted
  running --> cancelled: cooperative cancel
  running --> queued: retry (retryable types only)
  completed --> [*]
  failed --> [*]
  cancelled --> [*]
```

* State lives in the `experiments` table; results larger than a summary go to a JSON
  artifact in the storage directory.
* Progress and heartbeats are written from a separate session and are best-effort.
* On startup, runs left `running` by a dead worker are marked **failed** with an
  "Interrupted" message; they are never reported as successful.
* Per-user concurrency limits and an RQ job timeout bound resource use.
* Deterministic experiment types (benchmark, forecast) may retry once on unexpected errors.

## Storage

* PostgreSQL holds metadata and normalised results (see [ER_DIAGRAM.md](ER_DIAGRAM.md)).
* Uploaded datasets and trained model artifacts are files under `DRIFTLENS_STORAGE_DIR`
  with server-generated names; their SHA-256 is stored and re-verified on read.
* Large binaries are deliberately kept out of PostgreSQL.

## Configuration

All settings are environment variables prefixed `DRIFTLENS_` (see `.env.example`). The
app refuses to start without a non-placeholder `DRIFTLENS_SECRET_KEY` of at least 32
characters.
