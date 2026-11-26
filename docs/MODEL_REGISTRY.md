# Model registry

## Entities

* **Model** - name, description, type, task (binary / multiclass classification,
  regression), evaluation metrics, thresholds, status (active / archived) and the
  explicitly promoted `active_version_id`.
* **Model version** - immutable: version label, source, features (and which are
  categorical), target column, artifact path and SHA-256, training configuration
  (algorithm, parameters, seed, class order, train/test sizes, training dataset
  checksum), held-out metrics, environment versions, reference dataset version and parent
  version (lineage).

## Two kinds of versions

| Source | Created by | Executed by DriftLens? | Used for |
|---|---|---|---|
| `internal` | Retraining studio (`POST /retraining`) | Yes, after checksum verification | stress tests, explanations, comparisons, monitoring |
| `metadata_only` | `POST /models/{id}/versions` (no file) | Never | monitoring via uploaded predictions or SDK ingestion |

There is deliberately **no endpoint that accepts a model file**. Pickle and joblib can
execute arbitrary code on load, so uploads are treated as untrusted and never
deserialised. A test asserts that no `/models` route accepts multipart uploads.

## Training (Retraining studio)

* Algorithms: logistic regression, random forest, gradient boosting, XGBoost (classification);
  ridge, random forest, gradient boosting, XGBoost (regression).
* Preprocessing (median imputation + scaling for numerical, constant imputation + one-hot
  with unknown-category handling for categorical) is part of the scikit-learn pipeline,
  so it is fitted on the training split only.
* Splits are time-aware (train on the past) when a timestamp column is given, stratified
  otherwise. The target can never be a feature.
* The candidate is registered as a new version and **not promoted**; promotion is an
  explicit, audited API call. When a comparison version is given, both are evaluated on
  the candidate's held-out split.

## Promotion and rollback

`POST /models/{id}/versions/{vid}/promote` sets the active version and writes an audit
event with the previous and new version. Rolling back is promoting the earlier version.
