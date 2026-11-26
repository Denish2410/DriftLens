"""Prediction (output) drift monitoring.

Compares the model's outputs on reference vs current data. This measures how
the *outputs* changed, not whether the model got worse: prediction drift alone
is never evidence of performance degradation and must not trigger retraining
on its own (see ``interpretation`` in the returned report).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_engine.drift.chi_square import ChiSquareDetector
from ml_engine.drift.ks_test import KSDetector
from ml_engine.drift.psi import PSIDetector
from ml_engine.drift.total_variation import TotalVariationDetector

NOTE = (
    "Prediction drift describes changes in model outputs. It does not measure accuracy; "
    "confirm degradation with ground-truth labels before acting."
)


def _summary(x: np.ndarray) -> dict[str, float]:
    q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "min": float(x.min()),
        "max": float(x.max()),
        **{
            k: float(v)
            for k, v in zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], q, strict=True)
        },
    }


def classification_prediction_drift(
    ref_pred: Any,
    cur_pred: Any,
    ref_proba: Any | None = None,
    cur_proba: Any | None = None,
    low_confidence: float = 0.6,
) -> dict[str, Any]:
    """``*_proba``: 1-D P(positive) or 2-D class probabilities (confidence = row max)."""
    rp, cp = pd.Series(ref_pred).astype(str), pd.Series(cur_pred).astype(str)
    classes = sorted(set(rp) | set(cp))
    ref_share = rp.value_counts(normalize=True).reindex(classes, fill_value=0.0)
    cur_share = cp.value_counts(normalize=True).reindex(classes, fill_value=0.0)
    report: dict[str, Any] = {
        "task": "classification",
        "class_frequencies": [
            {
                "class": c,
                "reference_share": float(ref_share[c]),
                "current_share": float(cur_share[c]),
                "change": float(cur_share[c] - ref_share[c]),
            }
            for c in classes
        ],
        "tests": {
            "predicted_class_chi_square": ChiSquareDetector().detect(rp, cp).to_dict(),
            "predicted_class_tvd": TotalVariationDetector().detect(rp, cp).to_dict(),
        },
        "interpretation": NOTE,
    }
    if ref_proba is not None and cur_proba is not None:
        ra, ca = np.asarray(ref_proba, float), np.asarray(cur_proba, float)
        rconf = np.maximum(ra, 1 - ra) if ra.ndim == 1 else ra.max(axis=1)
        cconf = np.maximum(ca, 1 - ca) if ca.ndim == 1 else ca.max(axis=1)
        report["confidence"] = {
            "reference": _summary(rconf),
            "current": _summary(cconf),
            "low_confidence_threshold": low_confidence,
            "reference_low_confidence_rate": float((rconf < low_confidence).mean()),
            "current_low_confidence_rate": float((cconf < low_confidence).mean()),
        }
        report["tests"]["confidence_ks"] = KSDetector().detect(rconf, cconf).to_dict()
        if ra.ndim == 1:
            report["tests"]["probability_psi"] = PSIDetector().detect(ra, ca).to_dict()
    report["drift_detected"] = any(t["drift_detected"] for t in report["tests"].values())
    return report


def regression_prediction_drift(
    ref_pred: Any, cur_pred: Any, extreme_quantile: float = 0.99
) -> dict[str, Any]:
    r, c = np.asarray(ref_pred, float), np.asarray(cur_pred, float)
    r, c = r[np.isfinite(r)], c[np.isfinite(c)]
    if len(r) == 0 or len(c) == 0:
        return {
            "task": "regression",
            "available": False,
            "reason": "empty predictions",
            "interpretation": NOTE,
        }
    lo, hi = np.quantile(r, [1 - extreme_quantile, extreme_quantile])
    tests = {"ks": KSDetector().detect(r, c).to_dict(), "psi": PSIDetector().detect(r, c).to_dict()}
    return {
        "task": "regression",
        "available": True,
        "reference": _summary(r),
        "current": _summary(c),
        "mean_change": float(c.mean() - r.mean()),
        "variance_ratio": float(c.var() / r.var()) if r.var() > 0 else None,
        "extreme_bounds": {"low": float(lo), "high": float(hi)},
        "reference_extreme_rate": float(((r < lo) | (r > hi)).mean()),
        "current_extreme_rate": float(((c < lo) | (c > hi)).mean()),
        "tests": tests,
        "drift_detected": any(t["drift_detected"] for t in tests.values()),
        "interpretation": NOTE,
    }
