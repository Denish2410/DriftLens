import numpy as np
import pytest

from ml_engine.datasets.synthetic import make_churn
from ml_engine.drift.analysis import analyze_drift
from ml_engine.explainability.attributions import (
    compare_attributions,
    local_explanation,
    permutation_feature_importance,
    shap_summary,
    shap_values,
)
from ml_engine.explainability.investigation import rank_features
from ml_engine.models.adapters import PipelineAdapter
from ml_engine.models.training import TrainingConfig, train_model


@pytest.fixture(scope="module")
def trained():
    d = make_churn(3000, seed=4)
    m = train_model(
        d.frame,
        TrainingConfig(
            "binary_classification",
            d.target,
            d.features,
            d.categorical,
            algorithm="logistic_regression",
        ),
    )
    return d, PipelineAdapter(m), m


def test_permutation_importance_finds_true_drivers(trained):
    d, adapter, m = trained
    res = permutation_feature_importance(adapter, m.test_frame, d.target, n_repeats=3)
    top3 = {r["feature"] for r in res["features"][:3]}
    assert "contract" in top3 or "tenure_months" in top3
    assert res["sample_size"] == len(m.test_frame)


def test_shap_additivity_and_summary(trained):
    d, adapter, m = trained
    sv = shap_values(adapter, m.test_frame, d.frame, max_rows=40, max_background=30)
    assert sv["values"].shape == (40, len(d.features))
    sample = m.test_frame.sample(40, random_state=0)
    pred = adapter.predict_proba(sample)
    recon = sv["base_values"] + sv["values"].sum(axis=1)
    np.testing.assert_allclose(recon, pred, atol=1e-6)
    summary = shap_summary(sv)
    assert summary["sample_size"] == 40 and len(summary["features"]) == len(d.features)
    local = local_explanation(sv, 0)
    assert local["prediction"] == pytest.approx(pred[0], abs=1e-6)


def test_attribution_comparison(trained):
    d, adapter, m = trained
    ref = shap_values(adapter, m.test_frame, d.frame, max_rows=30, max_background=20)
    shifted = m.test_frame.assign(tenure_months=m.test_frame["tenure_months"] + 30)
    cur = shap_values(adapter, shifted, d.frame, max_rows=30, max_background=20)
    rows = compare_attributions(ref, cur)
    assert {r["feature"] for r in rows} == set(d.features)


def test_investigation_ranks_drifted_important_feature_first(trained):
    d, adapter, m = trained
    cur = d.frame.assign(tenure_months=d.frame["tenure_months"] * 0.3)
    drift = analyze_drift(d.frame[d.features], cur[d.features]).to_dict()
    imp = permutation_feature_importance(adapter, m.test_frame, d.target, n_repeats=2)["features"]
    quality = {"issues": [{"column": "usage_hours", "check": "outliers", "severity": "medium"}]}
    res = rank_features(drift, imp, quality, performance_degraded=True)
    assert res["features"][0]["feature"] == "tenure_months"
    assert res["features"][0]["label"] == "potential contributor"
    assert any("quality" in e for f in res["features"] for e in f["evidence"])
    assert "not causation" in res["disclaimer"]
