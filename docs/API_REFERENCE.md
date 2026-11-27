# API reference

The live OpenAPI document is served at `/api/v1/openapi.json` with interactive docs at
`/api/v1/docs`. All routes are versioned under `/api/v1`. Project resources are nested
under `/projects/{project_id}` and require the caller to own the project.

## Conventions

* Auth: `Authorization: Bearer <access token>`; ingestion uses `X-API-Key`.
* Errors: `{"error": {"code", "message", "details"}}` with codes `validation_error`
  (422), `unauthorized` (401), `not_found` (404), `conflict` (409), `payload_too_large`
  (413), `rate_limited` (429), `internal_error` (500, no internals exposed).
* Lists: `?page=1&size=20&sort=-created_at` → `{items, total, page, size}`; `size` ≤ 100.
* Long-running work returns **202** with an experiment; poll
  `GET /projects/{id}/experiments/{experiment_id}`.

## Endpoints

| Group | Method & path | Purpose |
|---|---|---|
| Health | `GET /health`, `GET /ready` | liveness; readiness (database + storage) |
| Auth | `POST /auth/register`, `/auth/login`, `/auth/refresh`, `/auth/logout` | account and token lifecycle |
| | `GET /auth/me`, `PATCH /auth/me/settings`, `POST /auth/me/password` | profile and settings |
| Catalog | `GET /catalog/detectors`, `/catalog/perturbations` | available methods |
| Projects | `GET/POST /projects`, `GET/PATCH/DELETE /projects/{id}?confirm=<name>` | CRUD with confirmed delete |
| | `GET /projects/{id}/overview`, `/audit` | dashboard data, audit trail |
| | `GET/POST /projects/{id}/api-keys`, `DELETE /api-keys/{key_id}` | ingestion keys (shown once) |
| Models | `GET/POST /projects/{id}/models`, `GET/PATCH /models/{model_id}` | registry, archive |
| | `GET/POST /models/{model_id}/versions`, `POST .../versions/{vid}/promote` | metadata-only versions, explicit promotion |
| | `GET /models/versions/all`, `GET /models/{model_id}/comparison` | selectors, version comparison |
| Datasets | `GET/POST /projects/{id}/datasets`, `POST /datasets/{did}/versions` (multipart) | upload CSV/JSON with column roles |
| | `POST /datasets/demo?demo=…` | synthetic demo data |
| | `GET /datasets/versions/{vid}/profile`, `/preview`, `/schema-diff?against=` | inspection |
| Monitoring | `POST /projects/{id}/drift`, `/data-quality`, `/performance` | synchronous analyses |
| | `GET /analyses`, `/analyses/{aid}`, `/drift/history?feature=&detector=` | stored results |
| Estimation | `POST/GET /projects/{id}/calibration-profiles`, `GET /calibration-profiles/{pid}` | fit and validate a calibrator on held-out labelled reference data (binary classifiers only); unsuitable data is stored with status `unavailable` |
| | `POST/GET /projects/{id}/performance-estimates`, `GET /performance-estimates/{eid}` | label-free accuracy from a dataset version or a window of ingested predictions; `kind` is `estimated` or `unavailable`, never `measured`; measured accuracy on any labelled rows is returned separately; `reportable` is false for synthetic or test data |
| Experiments | `POST /simulations`, `/stress-tests`, `/benchmarks`, `/forecasts`, `/explainability`, `/retraining` | queue lab runs (202) |
| | `GET /experiments`, `/experiments/{eid}`, `/artifact`, `/vulnerability-map`, `/cells?scenario=&severity=`; `POST /experiments/{eid}/cancel` | status, results, drill-down, cancel |
| Incidents | `GET /incidents`, `/incidents/{iid}`, `/events`; `POST /incidents/{iid}/transition`, `/notes` | lifecycle |
| Recommendations | `GET /recommendations`, `POST /recommendations/{rid}/{accept or dismiss}` | review |
| Ingestion | `POST /ingest/predictions`, `POST /ingest/labels` (X-API-Key) | SDK ingestion, idempotent |
| | `GET /projects/{id}/predictions/stats?model_version_id=` | counts, latency, matched-label performance |
| Reports | `POST /projects/{id}/reports`, `GET /reports`, `GET /reports/{rid}/export?format=json,csv,html` | generation and export |

## Example: run a drift analysis

```bash
curl -X POST "$API/projects/1/drift" -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"reference_dataset_version_id": 1, "current_dataset_version_id": 2,
       "correction": "benjamini_hochberg", "vote": "majority"}'
```
