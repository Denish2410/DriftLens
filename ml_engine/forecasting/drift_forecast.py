"""Forecasting of historical drift metrics (not of model failure).

Methods: naive (last value), moving average, simple exponential smoothing and
Holt's linear trend (statsmodels). Each method is backtested with a rolling
origin over the history; the method with the lowest backtest MAE is used and
always compared with the naive baseline. Prediction intervals are empirical,
built from backtest errors at each horizon. Forecasts are refused when the
history is too short. A forecast of a drift *metric* crossing a threshold is a
risk signal, not a prediction that the model will fail, and cannot anticipate
unexpected external events.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt

MIN_HISTORY = 12
METHODS = ("naive", "moving_average", "exponential_smoothing", "holt")
CAVEAT = (
    "Forecasts extrapolate the historical drift metric only. They do not predict model "
    "failure and cannot anticipate unexpected events."
)


def _forecast(method: str, y: np.ndarray, h: int, window: int = 5) -> np.ndarray:
    if method == "naive":
        return np.repeat(y[-1], h)
    if method == "moving_average":
        return np.repeat(y[-window:].mean(), h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "exponential_smoothing":
            fit = ExponentialSmoothing(y, trend=None, initialization_method="estimated").fit()
        elif method == "holt":
            fit = Holt(y, initialization_method="estimated", damped_trend=True).fit()
        else:
            raise ValueError(f"unknown method {method!r}")
    return np.asarray(fit.forecast(h), dtype=float)


def backtest(y: np.ndarray, method: str, horizon: int, min_train: int) -> np.ndarray:
    """Rolling-origin errors with shape (origins, horizon); NaN where beyond the data."""
    errs = []
    for origin in range(min_train, len(y) - 1):
        h = min(horizon, len(y) - origin)
        pred = _forecast(method, y[:origin], h)
        row = np.full(horizon, np.nan)
        row[:h] = y[origin : origin + h] - pred
        errs.append(row)
    return np.asarray(errs)


def forecast_drift_metric(
    values: list[float],
    horizon: int = 7,
    threshold: float | None = None,
    methods: tuple[str, ...] = METHODS,
    level: float = 0.9,
) -> dict[str, Any]:
    y = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(y)):
        raise ValueError("history must be finite")
    if len(y) < MIN_HISTORY:
        return {
            "available": False,
            "reason": f"need at least {MIN_HISTORY} observations, got {len(y)}",
            "caveat": CAVEAT,
        }
    if not 1 <= horizon <= 60:
        raise ValueError("horizon must be between 1 and 60")
    min_train = max(MIN_HISTORY // 2, len(y) // 2)
    scores, errors = {}, {}
    for m in methods:
        e = backtest(y, m, horizon, min_train)
        errors[m] = e
        scores[m] = {
            "mae": float(np.nanmean(np.abs(e))),
            "rmse": float(np.sqrt(np.nanmean(e**2))),
            "origins": len(e),
        }
    best = min(scores, key=lambda m: scores[m]["mae"])
    point = _forecast(best, y, horizon)
    alpha = (1 - level) / 2
    lo_q = np.nanquantile(errors[best], alpha, axis=0)
    hi_q = np.nanquantile(errors[best], 1 - alpha, axis=0)
    # Horizons with no backtest coverage fall back to the widest observed band.
    lo_q = np.where(np.isnan(lo_q), np.nanmin(lo_q), lo_q)
    hi_q = np.where(np.isnan(hi_q), np.nanmax(hi_q), hi_q)
    lower, upper = point + lo_q, point + hi_q

    crossing = None
    if threshold is not None:
        point_idx = np.flatnonzero(point >= threshold)
        upper_idx = np.flatnonzero(upper >= threshold)
        crossing = {
            "threshold": threshold,
            "already_above": bool(y[-1] >= threshold),
            "expected_step": int(point_idx[0]) + 1 if len(point_idx) else None,
            "possible_step": int(upper_idx[0]) + 1 if len(upper_idx) else None,
        }
    naive_mae = scores.get("naive", {}).get("mae")
    return {
        "available": True,
        "method": best,
        "horizon": horizon,
        "forecast": point.tolist(),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "interval_level": level,
        "backtest": scores,
        "beats_naive": None if naive_mae is None else bool(scores[best]["mae"] < naive_mae),
        "threshold_crossing": crossing,
        "history_length": len(y),
        "caveat": CAVEAT,
    }
