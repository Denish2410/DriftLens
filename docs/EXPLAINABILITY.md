# Explainability and root-cause investigation

## Attributions

* **Permutation importance** (scikit-learn) in the original feature space, scored with
  ROC-AUC (binary), accuracy (multiclass) or negative RMSE (regression), on a
  deterministic sample of up to 2,000 labelled rows; the sample size and number of
  repeats are reported.
* **SHAP** values via SHAP's permutation explainer on the preprocessed matrix with an
  independent masker over a background sample (≤ 100 rows). One-hot columns of a
  categorical feature are summed back to the original feature, which preserves
  additivity: the unit tests check that base value + Σ SHAP equals the model's
  probability for every explained row to 1e-6.
* **Global summary**: mean |SHAP| and mean SHAP per feature.
* **Local explanation**: base value and per-feature contributions for individual rows
  (waterfall data).
* **Attribution shift**: mean |SHAP| on reference vs current data per feature.

## Investigation priorities

`rank_features` combines four normalised signals per feature:

| Signal | Source | Weight |
|---|---|---|
| drift | share of detectors flagging the feature, scaled by effect size | 0.35 |
| importance | permutation or SHAP importance relative to the top feature | 0.30 |
| quality | severity of data-quality issues on the feature | 0.20 |
| stress | stress-test loss AUC relative to the most sensitive feature | 0.15 |

Each ranked feature carries its evidence strings and is labelled a **potential
contributor**. The output states explicitly that priorities reflect association, not
causation. A test checks that a drifted, important feature ranks first.

## Cost control

SHAP is the most expensive operation in DriftLens; explanation jobs run in the
background, explain at most 1,000 rows and always report the sample and background sizes.
