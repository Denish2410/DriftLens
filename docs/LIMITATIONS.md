# Limitations

Honest boundaries of the current implementation.

## Scope

* **External model execution is not supported.** Uploaded model files are never
  executed; ONNX adapters are not implemented. External models are monitored through
  ingested predictions (metadata-only versions). Stress tests, explanations and
  retraining comparisons require models trained inside DriftLens.
* **Label-free estimation covers binary accuracy only** and depends on calibration
  holding in production. Executed validation shows it fails under label (prevalence)
  shift and concept drift, sometimes without any warning (docs/PERFORMANCE_ESTIMATION.md).
  Estimated precision, recall, F1, multiclass and regression estimation are not implemented.
* **SHAP summaries cover binary classifiers and regressors.** Multiclass models get
  permutation importance only.
* **PDF export** relies on the browser's print-to-PDF of the HTML report.
* **MLflow** logging is optional and only exercised when `DRIFTLENS_MLFLOW_TRACKING_URI`
  is set; it is not covered by automated tests.
* Analyses on ingested prediction events are summary statistics and metrics; drift
  analyses currently operate on uploaded dataset versions.

## Statistical

* Distance thresholds (PSI 0.2, Wasserstein 0.1 σ, JS/Hellinger 0.1, AUC 0.55) are
  conventional heuristics, not universal truths; the Detector Arena can calibrate them.
* Per-window calibration does not control stream-level false alarms (see
  DETECTOR_BENCHMARKS.md).
* Failure boundaries are empirical for the tested grid, dataset and scenario.
* The `preserved` label policy assumes measurement corruption leaves true labels
  unchanged - a modelling assumption, stated in every result.
* Investigation priorities and recommendations express association, not causation.

## Engineering

* Benchmarks were measured on a 2-vCPU Linux container, not on the target MacBook Air M4.
* The ingestion rate limiter is in-process (per API replica).
* Datasets are loaded fully into memory; the default limit is 1,000,000 rows.
* The development environment used for this work had no Docker daemon, so the images
  are built only in CI (`docker` job); the full compose stack has not been run end to end.
* The frontend bundle is a single ~0.9 MB chunk; route-level code splitting is future work.
