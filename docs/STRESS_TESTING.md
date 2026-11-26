# Stress testing

```mermaid
flowchart TB
  A[Evaluation dataset with labels] --> B[Baseline inference + metrics]
  A --> C{for each scenario x severity x trial}
  C --> D[Perturb a copy with seed = f(seed, scenario, severity, trial)]
  D --> E{label policy}
  E -->|preserved / resampled| F[use original labels]
  E -->|requires_oracle + oracle| G[relabel with ground-truth oracle]
  E -->|requires_oracle, no oracle| H[performance unavailable; outputs still analysed]
  F --> I[real model inference, latency]
  G --> I
  H --> I
  I --> J[trial record]
  J --> K[aggregate: mean, std, 95% t-CI, loss, pass/fail]
  K --> L[failure boundaries + vulnerability map]
```

## Configuration

* model version (must be **internal**: trained in DriftLens and checksum-verified),
* evaluation dataset containing the target column,
* scenarios: perturbation + features (+ parameters),
* severities in [0, 1], number of trials (1-20), metric and minimum acceptable value,
* seed. Each trial seed is derived with `numpy.random.SeedSequence([seed, scenario,
  severity, trial])`, so runs are reproducible and trials are independent.

## Perturbations and label validity

| Perturbation | Label policy | Rationale |
|---|---|---|
| gaussian_noise, scaling_change, missing_injection, outlier_injection, unseen_category_injection | preserved | measurement corruption: the entity (and its true label) is unchanged |
| category_frequency_shift, class_prevalence_shift | resampled | rows are resampled, never edited |
| mean_shift, variance_shift, correlation_change | requires_oracle | inputs describe a different population |

Demo datasets ship with their generating oracle, so `requires_oracle` scenarios on demo
data are relabelled honestly. For other data those cells are recorded as unavailable.

## Outputs per (scenario, severity)

Mean, standard deviation and 95 % t-interval of the metric across trials; absolute and
relative loss vs baseline (oriented so positive = worse for both higher- and
lower-is-better metrics); pass/fail against the requirement; mean prediction shift and
confidence; inference latency per row; counts of measured and failed trials. Errors are
recorded per trial and never counted as successes. Cancellation is cooperative and
leaves completed trials intact.

## Measured example

Churn demo (5,000 rows, random forest, 1,250 held-out rows), 3 scenarios × 5 severities
× 3 trials: 45 trials in 3.0 s on a 2-vCPU container; baseline ROC-AUC 0.794; mean
inference latency 0.035 ms per row (`scripts/run_benchmarks.py`).
