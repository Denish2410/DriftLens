# Model card: demo models trained by DriftLens

These models exist to demonstrate monitoring and stress testing. They are not intended
for real decisions.

| Item | Customer churn reference model |
|---|---|
| Training data | synthetic `customer_churn`, 5,000 rows, seed 0 |
| Algorithm | random forest, 100 trees, `min_samples_leaf=2`, seed 0 |
| Split | stratified 75 / 25 |
| Preprocessing | median imputation (numerical); constant imputation + one-hot with unknown handling (categorical) |
| Held-out ROC-AUC | 0.794 (1,250 rows; measured by `scripts/run_benchmarks.py`) |
| Inference latency | 0.035 ms per row in batch, 2-vCPU container |

Models trained through the Retraining studio record, in their version entry: algorithm,
parameters, seed, class order, train/test sizes, training dataset SHA-256, held-out
metrics (with undefined metrics marked) and library versions.

## Intended use

Demonstrating drift detection, stress testing, explainability and retraining workflows.

## Out-of-scope use

Any decision about real customers, properties or transactions.

## Robustness

Use the Stress testing lab to measure behaviour under noise, missing values, unit errors
and covariate shift; results are empirical for the tested conditions only.
