import numpy as np
import pytest
from sklearn import metrics as skm

from ml_engine.performance.metrics import (
    classification_metrics,
    expected_calibration_error,
    metric_value,
    regression_metrics,
)


def test_binary_metrics_match_sklearn(rng):
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 500), 0, 1)
    pred = (p > 0.5).astype(int)
    rep = classification_metrics(y, pred, p)
    assert metric_value(rep, "accuracy") == pytest.approx(skm.accuracy_score(y, pred))
    assert metric_value(rep, "f1") == pytest.approx(skm.f1_score(y, pred))
    assert metric_value(rep, "roc_auc") == pytest.approx(skm.roc_auc_score(y, p))
    assert metric_value(rep, "pr_auc") == pytest.approx(skm.average_precision_score(y, p))
    assert metric_value(rep, "brier") == pytest.approx(skm.brier_score_loss(y, p))
    assert rep["confusion_matrix"] == skm.confusion_matrix(y, pred).tolist()


def test_single_class_auc_is_undefined_not_fabricated():
    rep = classification_metrics([1, 1, 1], [1, 0, 1], [0.9, 0.4, 0.8])
    assert rep["metrics"]["roc_auc"]["value"] is None
    assert "one class" in rep["metrics"]["roc_auc"]["reason"]


def test_precision_undefined_without_positive_predictions():
    rep = classification_metrics([0, 1, 0], [0, 0, 0])
    assert rep["metrics"]["precision"]["value"] is None


def test_multiclass_metrics(rng):
    y = rng.integers(0, 3, 300)
    proba = rng.dirichlet([1, 1, 1], 300)
    proba[np.arange(300), y] += 1
    proba /= proba.sum(axis=1, keepdims=True)
    pred = proba.argmax(axis=1)
    rep = classification_metrics(y, pred, proba, labels=[0, 1, 2])
    assert rep["task"] == "multiclass"
    assert metric_value(rep, "f1") == pytest.approx(skm.f1_score(y, pred, average="macro"))
    assert metric_value(rep, "roc_auc") == pytest.approx(
        skm.roc_auc_score(y, proba, multi_class="ovr")
    )


def test_empty_labels_unavailable():
    rep = classification_metrics([], [])
    assert rep["available"] is False


def test_probability_validation():
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [0, 1], [0.2, 1.4])


def test_ece_perfectly_calibrated_is_small(rng):
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(np.ones(100), np.zeros(100)) == pytest.approx(1.0)


def test_regression_metrics_match_sklearn(rng):
    y = rng.normal(10, 2, 400)
    yhat = y + rng.normal(0, 1, 400)
    rep = regression_metrics(y, yhat)
    assert metric_value(rep, "mae") == pytest.approx(skm.mean_absolute_error(y, yhat))
    assert metric_value(rep, "rmse") == pytest.approx(np.sqrt(skm.mean_squared_error(y, yhat)))
    assert metric_value(rep, "r2") == pytest.approx(skm.r2_score(y, yhat))
    assert metric_value(rep, "mape") == pytest.approx(skm.mean_absolute_percentage_error(y, yhat))


def test_regression_undefined_cases():
    rep = regression_metrics([0.0, 0.0, 0.0], [0.1, 0.0, -0.1])
    assert rep["metrics"]["mape"]["value"] is None
    assert rep["metrics"]["r2"]["value"] is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        regression_metrics([1.0, 2.0], [1.0])
