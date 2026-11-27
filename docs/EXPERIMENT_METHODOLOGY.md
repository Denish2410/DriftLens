# Experiment methodology

## Reproducibility

* Every experiment stores its full configuration, seed, model and dataset version ids,
  and the Python version; trained versions also store library versions.
* Datasets are immutable versions with SHA-256 checksums verified on every load.
  Simulations record the source checksum before and after (the source is never modified)
  and the generated checksum; the same configuration and seed reproduce byte-identical data.
* Stress-test trial seeds come from `SeedSequence([seed, scenario, severity, trial])`.
* Benchmarks keep tuning seeds disjoint from evaluation seeds (validated).

## Leakage prevention

* Preprocessing lives inside the scikit-learn pipeline and is fitted on training rows only.
* Time-aware splits when timestamps exist; stratified splits otherwise.
* The target cannot be a feature (validated in the API schema and the engine).
* Retraining comparisons evaluate both versions on the candidate's held-out split.

## Label validity

Perturbations declare whether existing labels remain valid (`preserved`, `resampled`) or
not (`requires_oracle`). Invalid labels are never reused: they are replaced by oracle
labels when available, otherwise performance is reported as unavailable.

## Uncertainty

Stress-test cells report the trial standard deviation and a 95 % t-interval;
failure boundaries also report a conservative interval from pessimistic CI bounds.
Forecasts report empirical intervals from rolling-origin backtest errors. Drift tests
report p-values only where a genuine test exists, with multiple-testing correction.

## Imbalanced data

The fraud demo (~3 % positives) is evaluated with PR-AUC, recall, precision and
calibration error alongside accuracy, and stratified splits preserve prevalence.

## Honest failure reporting

Failed trials, failed experiments, cancelled runs and interrupted jobs are recorded with
their errors and never counted as successes. Undefined metrics are returned as `null`
with a reason.

## Measured vs estimated

Measured metrics come only from labels. Label-free accuracy estimates for binary
classifiers are stored and displayed as a separate kind (`estimated`), with their
calibration evidence, intervals and warnings, and are never substituted for measured
values (see PERFORMANCE_ESTIMATION.md).
