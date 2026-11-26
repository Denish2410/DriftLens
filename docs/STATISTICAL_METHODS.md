# Statistical methods

Every two-sample detector returns: name, version, input requirements, statistic,
threshold, p-value (genuine tests only), sample sizes, decision, effect size, duration
and an interpretation. Missing and infinite values are removed and **counted** in
`details`. Samples below `min_samples` return `insufficient_data` instead of a decision;
tests whose assumptions fail return `not_applicable`.

## Numerical

| Detector | Statistic | Decision | Notes |
|---|---|---|---|
| `ks_test` | D = sup\|F_ref − F_cur\| | p < α (default 0.05) | SciPy `ks_2samp`; D is the effect size; heavy ties flagged (test is conservative for discrete data). |
| `psi` | Σ (q−p)·ln(q/p) over reference-quantile bins | PSI > 0.2 | ε = 1e-6 smoothing; constant references get three bins (below / at / above). Bands: <0.1 stable, 0.1–0.2 moderate, >0.2 significant. No p-value. |
| `wasserstein` | W1 / std(reference) | > 0.1 | Normalised so one threshold works across units; raw W1 used (and flagged) for constant references. No p-value. |
| `jensen_shannon` | √JSD, base 2, shared-edge histograms | > 0.1 | Bounded [0, 1]. No p-value. |
| `hellinger` | √(1 − Σ√(p·q)) | > 0.1 | Bounded [0, 1]. No p-value. |

## Categorical

| Detector | Statistic | Decision | Notes |
|---|---|---|---|
| `chi_square` | Pearson χ² on a 2×k table | p < α | Rare categories pooled into `__other__`; if Cochran's rule (no expected count < 1, ≥ 80 % ≥ 5) still fails the result is `not_applicable` with no p-value. Cramér's V as effect size. |
| `jensen_shannon_categorical` | √JSD over category proportions | > 0.1 | |
| `total_variation` | ½ Σ\|p − q\| | > 0.1 | Reports the largest per-category changes. |
| `unseen_categories` | share of current rows with categories absent in reference | > 0.01 | Lists unseen and disappeared categories. |

## Multivariate

| Detector | Method | Decision |
|---|---|---|
| `pca_reconstruction` | Fit scaler + PCA (90 % variance) on half of the reference; one-sided Mann-Whitney U compares per-row reconstruction errors of the held-out half vs current. Catches correlation changes invisible to marginals. | p < α |
| `mmd` | Unbiased RBF-kernel MMD² with median-heuristic bandwidth; seeded permutation test (p = (exceed+1)/(B+1)). Subsamples to 500 rows per side and reports sizes. | p < α |
| `classifier_two_sample` | Cross-validated ROC-AUC of a gradient-boosting domain classifier (reference vs current); categoricals one-hot encoded. Reports the most discriminative features. | AUC > 0.55 |

## Streaming

| Detector | Input | Rule |
|---|---|---|
| `adwin` | any bounded stream | River's ADWIN (δ = 0.002): drop the old sub-window when sub-window means differ significantly. |
| `page_hinkley` | monitored signal | m_t = Σ(x_i − x̄_i − δ); alarm when m_t − min m > λ (λ = 50, δ = 0.005). Detects increases. |
| `ddm` | binary error stream (requires labels) | alarm when p_t + s_t ≥ p_min + 3·s_min; warning at 2·s_min. |

## Multiple-testing correction

`adjust_p_values` implements Bonferroni and Benjamini-Hochberg (with the step-up
monotonicity fix); verified against `statsmodels.multipletests`.

## Performance metrics

Classification and regression metrics are computed with scikit-learn, with undefined
cases returned as `value: null` plus a reason: ROC-/PR-AUC with one class present,
precision without positive predictions, R² with zero-variance targets, MAPE with zero
targets. Calibration error is the 10-bin expected calibration error. Metrics are never
computed on rows without ground truth.

## Validation

Each detector has unit tests against SciPy / scikit-learn / statsmodels reference
implementations or hand-computed values, plus edge cases: empty and tiny samples,
constant columns, missing and infinite values, unequal sample sizes, sparse categories,
and a false-positive-rate check for the KS test under the null.
