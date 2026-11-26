import numpy as np
import pandas as pd

from ml_engine.performance.monitoring import (
    EvalColumns,
    compare_to_reference,
    evaluate_frame,
    subgroup_performance,
    windowed_performance,
)
from ml_engine.performance.prediction_drift import (
    classification_prediction_drift,
    regression_prediction_drift,
)

COLS = EvalColumns(target="y", prediction="pred", probability="p", timestamp="ts")


def _frame(rng, n=600, label_rate=1.0, noise=0.2):
    y = rng.integers(0, 2, n)
    p = np.clip(y * 0.6 + rng.normal(0.2, noise, n), 0, 1)
    df = pd.DataFrame(
        {
            "y": y.astype(float),
            "pred": (p > 0.5).astype(int),
            "p": p,
            "ts": pd.date_range("2026-01-01", periods=n, freq="h"),
            "segment": rng.choice(["a", "b"], n),
        }
    )
    df.loc[rng.random(n) > label_rate, "y"] = np.nan
    return df


def test_unlabelled_rows_excluded_and_counted(rng):
    df = _frame(rng, label_rate=0.5)
    res = evaluate_frame(df, "binary_classification", COLS)
    assert res["labelled_rows"] + res["unlabelled_rows"] == len(df)
    assert res["n"] == res["labelled_rows"]


def test_no_labels_means_unavailable(rng):
    df = _frame(rng)
    df["y"] = np.nan
    res = evaluate_frame(df, "binary_classification", COLS)
    assert res["available"] is False and res["metrics"] == {}


def test_windowed_performance(rng):
    windows = windowed_performance(_frame(rng), "binary_classification", COLS, freq="1D")
    assert len(windows) == 25
    assert all("window_start" in w for w in windows)


def test_subgroups(rng):
    groups = subgroup_performance(_frame(rng), "binary_classification", COLS, "segment")
    assert {g["group"] for g in groups} == {"a", "b"}


def test_compare_to_reference_flags_degradation(rng):
    good = evaluate_frame(_frame(rng, noise=0.1), "binary_classification", COLS)
    bad = evaluate_frame(_frame(rng, noise=0.6), "binary_classification", COLS)
    findings = {f["metric"]: f for f in compare_to_reference(good, bad, {"f1": 0.05, "brier": 0.1})}
    assert findings["f1"]["degraded"] is True
    assert findings["brier"]["degraded"] is True  # lower-is-better handled


def test_compare_handles_unavailable():
    f = compare_to_reference({"metrics": {}}, {"metrics": {}}, {"f1": 0.1})
    assert f[0]["status"] == "unavailable" and f[0]["degraded"] is None


def test_classification_prediction_drift(rng):
    ref = rng.random(1000)
    cur = np.clip(rng.random(1000) * 0.5 + 0.5, 0, 1)
    rep = classification_prediction_drift(
        (ref > 0.5).astype(int), (cur > 0.5).astype(int), ref, cur
    )
    assert rep["drift_detected"]
    assert "does not measure accuracy" in rep["interpretation"]
    assert rep["confidence"]["current_low_confidence_rate"] >= 0


def test_regression_prediction_drift(rng):
    rep = regression_prediction_drift(rng.normal(0, 1, 2000), rng.normal(0, 3, 2000))
    assert rep["drift_detected"]
    assert rep["variance_ratio"] > 5
    assert rep["current_extreme_rate"] > rep["reference_extreme_rate"]
