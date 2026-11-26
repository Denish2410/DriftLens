import numpy as np
import pytest

from ml_engine.forecasting.drift_forecast import MIN_HISTORY, forecast_drift_metric


def test_refuses_short_history():
    res = forecast_drift_metric([0.1] * (MIN_HISTORY - 1))
    assert res["available"] is False


def test_trend_forecast_beats_naive_and_crosses_threshold():
    rng = np.random.default_rng(0)
    y = 0.02 + 0.01 * np.arange(40) + rng.normal(0, 0.002, 40)
    res = forecast_drift_metric(list(y), horizon=10, threshold=0.5)
    assert res["available"] and res["method"] in ("holt", "naive")
    assert res["beats_naive"] in (True, False)
    assert len(res["forecast"]) == len(res["lower"]) == len(res["upper"]) == 10
    assert all(
        lo <= f <= hi for lo, f, hi in zip(res["lower"], res["forecast"], res["upper"], strict=True)
    )
    crossing = res["threshold_crossing"]
    assert crossing["expected_step"] is not None and crossing["expected_step"] <= 10
    assert "do not predict model failure" in res["caveat"]


def test_stationary_series_no_crossing():
    rng = np.random.default_rng(1)
    res = forecast_drift_metric(list(0.05 + rng.normal(0, 0.005, 30)), horizon=5, threshold=0.2)
    assert res["threshold_crossing"]["expected_step"] is None
    assert set(res["backtest"]) == {"naive", "moving_average", "exponential_smoothing", "holt"}


def test_input_validation():
    with pytest.raises(ValueError):
        forecast_drift_metric([0.1] * 20 + [float("nan")])
    with pytest.raises(ValueError):
        forecast_drift_metric([0.1] * 20, horizon=0)
