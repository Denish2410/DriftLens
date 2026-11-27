"""Probability calibration for binary classifiers, fitted and validated on disjoint data.

A calibration *profile* is built from labelled reference data that the model did
not train on:

1. the reference rows are split (stratified, seeded) into a **fit** half and a
   **validation** half;
2. a calibrator (``platt``, ``isotonic`` or ``none``) is fitted on the fit half only;
3. calibration quality (ECE, MCE, Brier, reliability table) and the error of the
   confidence-based accuracy estimate are measured on the validation half only.

The profile also stores reference summaries (prevalence, predicted-positive rate,
probability histogram) used later to warn when production data no longer
resembles the data on which calibration was validated. Nothing here guarantees
that calibration stays valid under distribution or concept drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ml_engine.performance.metrics import expected_calibration_error

Method = Literal["none", "platt", "isotonic", "auto"]
EPS = 1e-6
HIST_BINS = 20
QUALITY_BANDS = ((0.02, "good"), (0.05, "acceptable"))
MIN_PROFILE_ROWS = 200


@dataclass
class Calibrator:
    """Monotone map from raw P(positive) to calibrated P(positive)."""

    method: Literal["none", "platt", "isotonic"]
    params: dict[str, Any] = field(default_factory=dict)

    def transform(self, proba: np.ndarray) -> np.ndarray:
        p = np.asarray(proba, dtype=float)
        if self.method == "none":
            return p.copy()
        if self.method == "platt":
            z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1))
            return 1.0 / (1.0 + np.exp(-(self.params["a"] * z + self.params["b"])))
        x, y = np.asarray(self.params["x"]), np.asarray(self.params["y"])
        return np.clip(np.interp(p, x, y), 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Calibrator:
        if d.get("method") not in ("none", "platt", "isotonic"):
            raise ValueError(f"unknown calibrator method {d.get('method')!r}")
        return cls(d["method"], dict(d.get("params", {})))


def resolve_method(method: Method, n_fit: int) -> Literal["none", "platt", "isotonic"]:
    """``auto``: isotonic needs plenty of data to avoid overfitting; Platt otherwise."""
    if method == "auto":
        return "isotonic" if n_fit >= 1000 else "platt"
    return method


def fit_calibrator(proba: np.ndarray, y: np.ndarray, method: Method = "auto") -> Calibrator:
    p, t = np.asarray(proba, float), np.asarray(y, int)
    if len(np.unique(t)) < 2:
        raise ValueError("calibration needs both classes in the fitting data")
    m = resolve_method(method, len(p))
    if m == "none":
        return Calibrator("none")
    if m == "platt":
        z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, t)
        return Calibrator("platt", {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])})
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, t)
    return Calibrator(
        "isotonic", {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    )


def reliability_table(proba: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    p, t = np.asarray(proba, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append(
            {
                "lower": float(edges[b]),
                "upper": float(edges[b + 1]),
                "count": int(m.sum()),
                "mean_predicted": float(p[m].mean()) if m.any() else None,
                "observed_rate": float(t[m].mean()) if m.any() else None,
            }
        )
    return rows


def calibration_metrics(proba: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, Any]:
    p, t = np.asarray(proba, float), np.asarray(y, int)
    table = reliability_table(p, t, bins)
    gaps = [abs(r["mean_predicted"] - r["observed_rate"]) for r in table if r["count"]]
    return {
        "n": len(p),
        "ece": expected_calibration_error(t, p, bins),
        "mce": float(max(gaps)) if gaps else None,
        "brier": float(np.mean((p - t) ** 2)),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(t.mean()),
        "reliability": table,
    }


def confidence_of_prediction(
    proba_raw: np.ndarray, proba_cal: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Predictions come from the *raw* score and threshold (the model's actual
    decision rule); the probability that each prediction is correct comes from the
    *calibrated* probability."""
    pred_pos = np.asarray(proba_raw) >= threshold
    conf = np.where(pred_pos, proba_cal, 1.0 - proba_cal)
    return pred_pos, conf


def quality_label(ece: float) -> str:
    for limit, label in QUALITY_BANDS:
        if ece <= limit:
            return label
    return "poor"


def probability_histogram(proba: np.ndarray, bins: int = HIST_BINS) -> list[float]:
    counts, _ = np.histogram(np.asarray(proba, float), bins=np.linspace(0, 1, bins + 1))
    return (counts / max(counts.sum(), 1)).tolist()


def build_calibration_profile(
    proba: np.ndarray,
    y: np.ndarray,
    method: Method = "auto",
    threshold: float = 0.5,
    seed: int = 0,
    validation_fraction: float = 0.5,
    min_rows: int = MIN_PROFILE_ROWS,
) -> dict[str, Any]:
    """Fit on one stratified part of labelled reference data, validate on the other."""
    p, t = np.asarray(proba, float), np.asarray(y)
    if p.ndim != 1 or p.shape != t.shape:
        raise ValueError("proba and y must be one-dimensional and aligned")
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between 0 and 1")
    if not 0.2 <= validation_fraction <= 0.8:
        raise ValueError("validation_fraction must be in [0.2, 0.8]")
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        return {
            "status": "unavailable",
            "reason": "reference probabilities contain non-finite or out-of-range values",
        }
    t = t.astype(int)
    if set(np.unique(t)) - {0, 1}:
        raise ValueError("labels must be encoded 0 (negative) / 1 (positive)")
    if len(p) < min_rows:
        return {
            "status": "unavailable",
            "reason": f"need at least {min_rows} labelled reference rows, got {len(p)}",
        }
    counts = np.bincount(t, minlength=2)
    if counts.min() < 10:
        return {
            "status": "unavailable",
            "reason": "each class needs at least 10 labelled reference rows",
        }

    idx = np.arange(len(p))
    fit_idx, val_idx = train_test_split(
        idx, test_size=validation_fraction, random_state=seed, stratify=t
    )
    cal = fit_calibrator(p[fit_idx], t[fit_idx], method)
    pv, tv = p[val_idx], t[val_idx]
    pv_cal = cal.transform(pv)
    raw_metrics = calibration_metrics(pv, tv)
    cal_metrics = calibration_metrics(pv_cal, tv)
    pred_pos, conf = confidence_of_prediction(pv, pv_cal, threshold)
    measured = float(np.mean(pred_pos == (tv == 1)))
    estimated = float(conf.mean())

    warnings = []
    quality = quality_label(cal_metrics["ece"])
    if quality == "poor":
        warnings.append(
            f"Calibrated ECE on validation data is {cal_metrics['ece']:.3f} (> 0.05); "
            "confidence-based estimates are unreliable for this model."
        )
    if len(val_idx) < 500:
        warnings.append(
            f"Only {len(val_idx)} validation rows; calibration error estimates are "
            "themselves noisy."
        )
    if counts.min() / counts.sum() < 0.05:
        warnings.append(
            "Reference data is highly imbalanced; calibration in the minority-class "
            "region rests on few rows."
        )
    return {
        "status": "ok",
        "calibrator": cal.to_dict(),
        "method_requested": method,
        "threshold": threshold,
        "seed": seed,
        "split": {
            "fit_rows": len(fit_idx),
            "validation_rows": len(val_idx),
            "validation_fraction": validation_fraction,
            "stratified": True,
        },
        "validation": {
            "raw": {k: v for k, v in raw_metrics.items() if k != "reliability"},
            "calibrated": {k: v for k, v in cal_metrics.items() if k != "reliability"},
            "reliability_raw": raw_metrics["reliability"],
            "reliability_calibrated": cal_metrics["reliability"],
            "measured_accuracy": measured,
            "estimated_accuracy": estimated,
            "accuracy_estimation_error": estimated - measured,
        },
        "quality": quality,
        "reference": {
            "rows": len(p),
            "positive_rate": float(t.mean()),
            "predicted_positive_rate": float(np.mean(p >= threshold)),
            "probability_histogram": probability_histogram(p),
        },
        "applicability": [
            "Valid only while production data resembles the reference data.",
            "Assumes P(y | model score) is the same in production as in reference data; "
            "label (prevalence) shift and concept drift both violate this.",
            f"Accuracy-estimate error was validated at threshold {threshold}.",
        ],
        "warnings": warnings,
    }
