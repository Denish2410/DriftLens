"""Label-free accuracy estimation for calibrated binary classifiers.

Idea
----
If a model's probabilities are calibrated, the prediction for row *i* is correct
with probability ``c_i`` = calibrated P(predicted class). The expected accuracy of
a batch is therefore ``mean(c_i)``.

Every result is one of three kinds, and the kind travels with the number:

* ``measured``    - computed from ground-truth labels (see ``metrics.py``);
* ``estimated``   - computed here from calibrated confidences, never from labels;
* ``unavailable`` - insufficient or invalid evidence, with a reason.

Uncertainty has two separate components, reported separately and never merged
silently:

1. **sampling**: even with perfect calibration the realised accuracy varies; given
   the ``c_i`` it is a Poisson-binomial mean with variance ``sum c_i(1-c_i) / n^2``;
2. **calibration allowance**: how wrong the estimate was on held-out reference
   validation data (``max(|accuracy estimation error|, ECE)``).

Neither component covers calibration changing in production. Prevalence shift
(label shift) and concept drift both break calibration; the estimator checks for
symptoms (prevalence and score-distribution shift vs reference) and warns, but a
quiet result is not proof that calibration still holds.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ml_engine.performance.calibration import (
    HIST_BINS,
    Calibrator,
    confidence_of_prediction,
    probability_histogram,
)

MIN_ROWS = 30
PREVALENCE_SHIFT_ABS = 0.05
PREVALENCE_RATIO = 1.5  # relative check matters for rare classes
PREVALENCE_MIN_ABS = 0.01
SCORE_PSI_LIMIT = 0.2
ASSUMPTIONS = [
    "Probabilities were calibrated on held-out labelled reference data.",
    "P(y | model score) in production equals that in the reference data; label shift and "
    "concept drift violate this and are not covered by the interval.",
    "Rows are treated as independent.",
    "The sampling interval describes variation of realised accuracy given calibrated "
    "confidences; the calibration allowance is the error observed on reference validation "
    "data, not a bound on future calibration error.",
]


class ClassOrderError(ValueError):
    """Raised when the binary class ordering is missing or inconsistent."""


def unavailable(reason: str, **extra: Any) -> dict[str, Any]:
    return {"kind": "unavailable", "metric": "accuracy", "value": None, "reason": reason, **extra}


def validate_class_order(classes: Sequence[Any] | None, positive_label: Any) -> tuple[Any, Any]:
    """Return (negative, positive) for an explicit two-class ordering."""
    if classes is None:
        raise ClassOrderError("class ordering is required to interpret probabilities")
    cls = list(classes)
    if len(cls) != 2 or cls[0] == cls[1]:
        raise ClassOrderError(f"binary estimation needs exactly two distinct classes, got {cls}")
    if positive_label not in cls:
        raise ClassOrderError(f"positive label {positive_label!r} is not one of {cls}")
    negative = cls[0] if cls[1] == positive_label else cls[1]
    return negative, positive_label


def positive_probability(
    proba: Any, classes: Sequence[Any] | None, positive_label: Any
) -> np.ndarray:
    """Extract P(positive) from a 1-D array (already positive-class) or a 2-column
    array whose columns follow ``classes``."""
    arr = np.asarray(proba, dtype=float)
    if arr.ndim == 1:
        if classes is not None:
            validate_class_order(classes, positive_label)
        return arr
    if arr.ndim == 2 and arr.shape[1] == 2:
        validate_class_order(classes, positive_label)
        assert classes is not None
        return arr[:, list(classes).index(positive_label)]
    raise ClassOrderError("probabilities must be 1-D P(positive) or an (n, 2) matrix")


def validate_probabilities(proba: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Return (probabilities, None) when valid, otherwise (None, unavailable result).

    Invalid values are never silently dropped: dropping them could bias the estimate.
    """
    p = np.asarray(proba, dtype=float)
    if p.ndim != 1:
        return None, unavailable("probabilities must be one-dimensional")
    if p.size == 0:
        return None, unavailable("no predictions to estimate from", n=0)
    non_finite = int(np.sum(~np.isfinite(p)))
    out_of_range = int(np.sum(np.isfinite(p) & ((p < 0) | (p > 1))))
    if non_finite or out_of_range:
        return None, unavailable(
            f"{non_finite} non-finite and {out_of_range} out-of-range probabilities; "
            "fix the inputs instead of estimating from a filtered subset",
            n=int(p.size),
            invalid={"non_finite": non_finite, "out_of_range": out_of_range},
        )
    return p, None


def _psi(ref_hist: Sequence[float], cur_hist: Sequence[float]) -> float:
    p = np.clip(np.asarray(ref_hist, float), 1e-6, None)
    q = np.clip(np.asarray(cur_hist, float), 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def estimate_accuracy(
    proba_positive: Any,
    profile: dict[str, Any] | None,
    threshold: float = 0.5,
    min_rows: int = MIN_ROWS,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Estimate accuracy of thresholded predictions from calibrated confidences.

    ``profile`` is a calibration profile from ``build_calibration_profile``. Without
    one the result is unavailable: raw confidences are not assumed trustworthy.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between 0 and 1")
    if not 0.5 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0.5, 1)")
    p, bad = validate_probabilities(proba_positive)
    if bad is not None:
        return bad
    assert p is not None
    n = int(p.size)
    if profile is None or profile.get("status") != "ok":
        return unavailable(
            "no calibration evidence: fit a calibration profile on held-out "
            "labelled reference data first",
            n=n,
        )
    if n < min_rows:
        return unavailable(f"need at least {min_rows} predictions, got {n}", n=n)

    cal = Calibrator.from_dict(profile["calibrator"])
    p_cal = cal.transform(p)
    pred_pos, conf = confidence_of_prediction(p, p_cal, threshold)
    estimate = float(conf.mean())
    z = float(stats.norm.ppf(0.5 + confidence_level / 2))
    sampling_sd = float(np.sqrt(np.sum(conf * (1 - conf))) / n)
    val = profile["validation"]
    allowance = float(max(abs(val["accuracy_estimation_error"]), val["calibrated"]["ece"]))
    lo_s, hi_s = estimate - z * sampling_sd, estimate + z * sampling_sd

    warnings = list(profile.get("warnings", []))
    if profile.get("quality") == "poor":
        warnings.append("Calibration quality on reference validation data is poor.")
    if abs(threshold - profile["threshold"]) > 1e-9:
        warnings.append(
            f"Threshold {threshold} differs from the validated threshold "
            f"{profile['threshold']}; the calibration allowance was measured at the "
            "validated threshold only."
        )
    ref = profile["reference"]
    expected_prevalence = float(p_cal.mean())
    prevalence_shift = expected_prevalence - ref["positive_rate"]
    ratio = expected_prevalence / max(ref["positive_rate"], 1e-9)
    relative_shift = abs(prevalence_shift) > PREVALENCE_MIN_ABS and (
        ratio > PREVALENCE_RATIO or ratio < 1 / PREVALENCE_RATIO
    )
    if abs(prevalence_shift) > PREVALENCE_SHIFT_ABS or relative_shift:
        warnings.append(
            f"Expected positive rate {expected_prevalence:.3f} differs from the "
            f"reference rate {ref['positive_rate']:.3f}; under label shift calibrated "
            "probabilities become biased and this estimate may be wrong."
        )
    score_psi = _psi(ref["probability_histogram"], probability_histogram(p, HIST_BINS))
    if score_psi > SCORE_PSI_LIMIT:
        warnings.append(
            f"Score distribution shifted from reference (PSI {score_psi:.3f}); "
            "calibration may not transfer to this data."
        )
    if n < 200:
        warnings.append(f"Small sample ({n} predictions): the sampling interval is wide.")

    exp_tp = float(p_cal[pred_pos].sum())
    exp_fp = float((1 - p_cal[pred_pos]).sum())
    exp_tn = float((1 - p_cal[~pred_pos]).sum())
    exp_fn = float(p_cal[~pred_pos].sum())
    return {
        "kind": "estimated",
        "metric": "accuracy",
        "value": estimate,
        "n": n,
        "threshold": threshold,
        "confidence_level": confidence_level,
        "sampling_interval": [max(0.0, lo_s), min(1.0, hi_s)],
        "sampling_sd": sampling_sd,
        "calibration_allowance": allowance,
        "interval": [max(0.0, lo_s - allowance), min(1.0, hi_s + allowance)],
        "predicted_positive_rate": float(pred_pos.mean()),
        "expected_positive_rate": expected_prevalence,
        "expected_confusion": {"tp": exp_tp, "fp": exp_fp, "tn": exp_tn, "fn": exp_fn},
        "shift_checks": {
            "prevalence_shift": prevalence_shift,
            "prevalence_ratio": ratio,
            "score_psi": score_psi,
            "reference_positive_rate": ref["positive_rate"],
        },
        "calibration": {
            "method": profile["calibrator"]["method"],
            "quality": profile["quality"],
            "validation_ece": val["calibrated"]["ece"],
            "validation_accuracy_error": val["accuracy_estimation_error"],
            "validated_threshold": profile["threshold"],
        },
        "assumptions": ASSUMPTIONS,
        "warnings": warnings,
    }


def compare_with_measured(
    estimate: dict[str, Any],
    proba_positive: Any,
    y_true: Any,
    threshold: float,
    positive_label: Any = 1,
) -> dict[str, Any]:
    """Score an estimate against labels that arrived later (validation only)."""
    if estimate.get("kind") != "estimated":
        return {"available": False, "reason": "no estimate to compare"}
    p = np.asarray(proba_positive, float)
    y = np.asarray(y_true)
    measured = float(np.mean((p >= threshold) == (y == positive_label)))
    lo, hi = estimate["interval"]
    return {
        "available": True,
        "measured": measured,
        "estimated": estimate["value"],
        "error": estimate["value"] - measured,
        "within_interval": bool(lo <= measured <= hi),
        "within_sampling_interval": bool(
            estimate["sampling_interval"][0] <= measured <= estimate["sampling_interval"][1]
        ),
    }


def estimate_windows(
    proba_positive: Any,
    timestamps: Any,
    profile: dict[str, Any] | None,
    freq: str = "1D",
    threshold: float = 0.5,
    y_true: Any | None = None,
    positive_label: Any = 1,
    min_rows: int = MIN_ROWS,
) -> list[dict[str, Any]]:
    """Per-window estimates; where labels exist the measured accuracy is shown beside
    the estimate (never instead of it)."""
    frame = pd.DataFrame(
        {
            "p": np.asarray(proba_positive, float),
            "ts": pd.to_datetime(timestamps, utc=True, errors="coerce", format="mixed"),
        }
    )
    if y_true is not None:
        frame["y"] = list(y_true)
    if frame["ts"].isna().all():
        raise ValueError("timestamps could not be parsed")
    out = []
    for start, part in frame.dropna(subset=["ts"]).groupby(pd.Grouper(key="ts", freq=freq)):
        if part.empty:
            continue
        est = estimate_accuracy(part["p"].to_numpy(), profile, threshold, min_rows)
        row: dict[str, Any] = {"window_start": start.isoformat(), "estimate": est}
        if "y" in part:
            lab = part[part["y"].notna()]
            row["labelled_rows"] = len(lab)
            row["measured_accuracy"] = (
                float(np.mean((lab["p"] >= threshold) == (lab["y"] == positive_label)))
                if len(lab)
                else None
            )
        out.append(row)
    return out
