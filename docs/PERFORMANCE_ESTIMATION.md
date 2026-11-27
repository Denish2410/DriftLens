# Label-free performance estimation

DriftLens can estimate the **accuracy** of a **binary classifier** before ground-truth
labels arrive, from calibrated prediction probabilities. Every result is one of:

| Kind | Meaning |
|---|---|
| `measured` | computed from ground-truth labels (performance monitoring) |
| `estimated` | computed here from calibrated confidences; never from labels |
| `unavailable` | insufficient or invalid evidence, with the reason |

An estimated number is always shown with the label **ESTIMATED**, its interval, its
assumptions and warnings. It never replaces a measured metric.

## Method

For row *i*, the model predicts positive when its raw score `s_i ≥ t` (its real decision
rule). A calibrator maps `s_i` to `p_i ≈ P(y=1 | s_i)`. The probability that the
prediction is correct is `c_i = p_i` for predicted positives and `1 − p_i` for predicted
negatives, so the expected accuracy of a batch is `mean(c_i)`.

### Calibration (`ml_engine/performance/calibration.py`)

1. Labelled reference rows the model did **not** train on are split, stratified and
   seeded, into a fit part and a validation part (default 50/50).
2. A calibrator is fitted on the fit part only: Platt scaling (logistic regression on the
   logit of the score) or isotonic regression; `auto` picks isotonic with ≥ 1,000 fit
   rows and Platt otherwise; `none` keeps raw scores.
3. On the validation part only: ECE, MCE, Brier and reliability tables (raw and
   calibrated), and the accuracy-estimate error (estimated minus measured accuracy at the
   validated threshold).
4. Quality: ECE ≤ 0.02 good, ≤ 0.05 acceptable, otherwise poor (with a warning).

**Leakage guard.** When the reference dataset is the model's own training dataset (same
SHA-256), the backend reproduces the deterministic held-out split recorded at training
time and uses only those rows; if it cannot reproduce the split it refuses. The
strategy used is stored with each profile.

### Uncertainty (reported as separate components)

* **Sampling interval**: given calibrated `c_i`, realised accuracy is a Poisson-binomial
  mean with variance `Σ c_i(1−c_i) / n²`; a normal 95% interval is reported.
* **Calibration allowance**: `max(|accuracy-estimate error on validation|, validation ECE)`.
* **Combined interval** = sampling interval widened by the allowance.

Neither component covers calibration **changing** in production.

### Validation of inputs

Empty inputs, NaN or infinite probabilities, and probabilities outside [0, 1] produce
`unavailable` with counts. Invalid rows are never silently dropped. Binary class
ordering must be explicit. Fewer than 30 predictions, or no calibration profile, also
produce `unavailable`. Regression and multiclass models are rejected as unsupported.

### Shift checks (warnings, not guarantees)

* expected positive rate vs reference positive rate: absolute difference > 0.05, or a
  ratio outside [2/3, 1.5] with at least 0.01 absolute difference (relative check for
  rare classes);
* PSI of the score histogram vs reference > 0.2;
* threshold different from the validated threshold; small samples; poor calibration.

## Validation results (executed)

`python scripts/validate_estimation.py --seed 0`. For each demo dataset and model:
train on 8,000 rows (seed 0), calibrate on the model's 40% held-out split, then
estimate on fresh production batches and compare with accuracy measured from the
generators' ground-truth labels. Calibration was isotonic in every case (`auto`, ≥ 1,000
fit rows).

| Dataset | Model | Scenario | Val. ECE | Estimated | Measured | Error | In interval | Shift warning |
|---|---|---|---|---|---|---|---|---|
| churn | logistic | same distribution | 0.023 | 0.790 | 0.772 | +0.018 | yes | no |
| churn | logistic | covariate shift | 0.023 | 0.857 | 0.845 | +0.012 | yes | yes |
| churn | logistic | missing values | 0.023 | 0.764 | 0.743 | +0.021 | yes | no |
| churn | logistic | prevalence shift | 0.023 | 0.750 | 0.635 | +0.114 | **no** | yes |
| churn | logistic | concept drift | 0.023 | 0.792 | 0.705 | +0.086 | **no** | **no** |
| churn | random forest | same distribution | 0.033 | 0.779 | 0.768 | +0.011 | yes | no |
| churn | random forest | covariate shift | 0.033 | 0.829 | 0.840 | −0.011 | yes | yes |
| churn | random forest | missing values | 0.033 | 0.766 | 0.735 | +0.031 | yes | no |
| churn | random forest | prevalence shift | 0.033 | 0.736 | 0.630 | +0.106 | **no** | yes |
| churn | random forest | concept drift | 0.033 | 0.773 | 0.704 | +0.070 | **no** | **no** |
| fraud | logistic | same distribution | 0.015 | 0.968 | 0.972 | −0.003 | yes | no |
| fraud | logistic | covariate shift | 0.015 | 0.948 | 0.945 | +0.003 | yes | yes |
| fraud | logistic | missing values | 0.015 | 0.976 | 0.969 | +0.007 | yes | no |
| fraud | logistic | prevalence shift | 0.015 | 0.967 | 0.933 | +0.034 | **no** | **no** |
| fraud | logistic | concept drift | 0.015 | 0.968 | 0.967 | +0.001 | yes | no |
| fraud | random forest | same distribution | 0.004 | 0.969 | 0.969 | +0.001 | yes | no |
| fraud | random forest | covariate shift | 0.004 | 0.941 | 0.934 | +0.007 | yes | yes |
| fraud | random forest | missing values | 0.004 | 0.978 | 0.967 | +0.011 | **no** | no |
| fraud | random forest | prevalence shift | 0.004 | 0.968 | 0.927 | +0.041 | **no** | **no** |
| fraud | random forest | concept drift | 0.004 | 0.969 | 0.969 | +0.001 | yes | no |

Scenarios: *covariate shift* = 0.4-severity mean shift of `tenure_months` / `amount`,
relabelled by the ground-truth oracle; *missing values* = 60% missing in two features;
*prevalence shift* = positives resampled to ~2.5× the base rate; *concept drift* = the
labelling rule changed with inputs unchanged.

### What the results show

* Without label or concept change, absolute error was 0.001–0.031 and the measured
  accuracy fell inside the interval in 11 of 12 runs. The miss (fraud, random forest,
  60% missing values) had error +0.011 against a very narrow interval.
* **Prevalence (label) shift broke every estimate** (error +0.034 to +0.114, never
  inside the interval). The warning fired on churn but **not on fraud**: there the
  scores barely moved (in a diagnostic run with the logistic model the expected positive
  rate went from 3.1% to 3.4% while the true rate rose to 7.3%), so neither unlabelled
  signal could see the change.
* **Concept drift is invisible without labels.** On churn the estimate was off by
  0.07–0.09 with no warning. On fraud, accuracy stayed near 0.97 because negatives
  dominate; the accuracy metric itself hides minority-class failures on imbalanced data.
* A unit test also shows that uncalibrated (raw) confidences mislead: over-confident
  scores overstate accuracy and under-confident scores understate it, which is why
  estimates require a validated calibration profile.

## Failure modes

1. Label shift, P(y) changing, makes calibrated probabilities biased.
2. Concept drift, P(y | x) changing, cannot be detected from inputs or scores.
3. Calibration fitted on a small or unrepresentative reference set.
4. Thresholds other than the validated one (the allowance was measured at one threshold).
5. Accuracy on imbalanced data can look healthy while the positive class fails.

Model confidence is **not automatically reliable** under distribution or concept drift.
Treat estimates as a monitoring signal until labels arrive, and compare them with
measured accuracy whenever labels do arrive (DriftLens shows both side by side).

## Reportability

Profiles and estimates computed from demo or simulation datasets, or explicitly marked
as test output, are stored with `reportable = false` and a reason, and the UI shows a
"Not reportable" banner.

## Scope

Binary accuracy only. Estimated precision, recall and F1, multiclass and regression
estimation are not implemented.
