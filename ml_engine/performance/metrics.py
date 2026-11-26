"""Classification and regression performance metrics with explicit undefined cases.

Every metric returns a :class:`MetricValue`; when a metric is mathematically
undefined for the given data (e.g. ROC-AUC with a single class present, MAPE
with zero targets) its value is ``None`` and ``reason`` says why. Accuracy is
never fabricated when labels are unavailable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn import metrics as skm


@dataclass(frozen=True)
class MetricValue:
    name: str
    value: float | None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ok(name: str, value: float) -> MetricValue:
    v = float(value)
    return MetricValue(
        name, v if np.isfinite(v) else None, None if np.isfinite(v) else "non-finite"
    )


def _undefined(name: str, reason: str) -> MetricValue:
    return MetricValue(name, None, reason)


def _validate_pair(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"length mismatch: y_true={yt.shape[0]} y_pred={yp.shape[0]}")
    return yt, yp


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """ECE for binary probabilities: sum_b |B|/n * |acc(B) - conf(B)| with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(proba, edges[1:-1], right=True), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - proba[mask].mean())
    return float(ece)


def classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_proba: Any | None = None,
    labels: list[Any] | None = None,
    positive_label: Any = 1,
) -> dict[str, Any]:
    """Compute classification metrics.

    ``y_proba``: for binary tasks a 1-D array of P(positive) or a 2-D array with
    one column per label (ordered as ``labels``); for multiclass a 2-D array.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    n = len(yt)
    if n == 0:
        return {"n": 0, "metrics": {}, "available": False, "reason": "no labelled rows"}
    labs = list(labels) if labels is not None else sorted(set(yt.tolist()) | set(yp.tolist()))
    binary = len(labs) <= 2
    present = set(yt.tolist())
    out: dict[str, MetricValue] = {}
    out["accuracy"] = _ok("accuracy", skm.accuracy_score(yt, yp))
    avg = "binary" if binary and positive_label in labs else "macro"
    kw: dict[str, Any] = {"zero_division": np.nan, "average": avg, "labels": labs}
    if avg == "binary":
        kw.pop("labels")
        kw["pos_label"] = positive_label
    for name, fn in (
        ("precision", skm.precision_score),
        ("recall", skm.recall_score),
        ("f1", skm.f1_score),
    ):
        val = fn(yt, yp, **kw)
        out[name] = (
            _ok(name, val)
            if np.isfinite(val)
            else _undefined(name, "no predicted or actual positives; metric undefined")
        )
    out["balanced_accuracy"] = (
        _ok("balanced_accuracy", skm.balanced_accuracy_score(yt, yp))
        if len(present) > 1
        else _undefined("balanced_accuracy", "only one class present")
    )

    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=float)
        if proba.shape[0] != n:
            raise ValueError("y_proba length mismatch")
        if np.any((proba < 0) | (proba > 1)) or np.any(~np.isfinite(proba)):
            raise ValueError("probabilities must be finite and within [0, 1]")
        if binary:
            p_pos = proba if proba.ndim == 1 else proba[:, labs.index(positive_label)]
            y_bin = (yt == positive_label).astype(int)
            if len(set(y_bin.tolist())) < 2:
                for m in ("roc_auc", "pr_auc"):
                    out[m] = _undefined(m, "only one class present in y_true")
            else:
                out["roc_auc"] = _ok("roc_auc", skm.roc_auc_score(y_bin, p_pos))
                out["pr_auc"] = _ok("pr_auc", skm.average_precision_score(y_bin, p_pos))
            clipped = np.clip(p_pos, 1e-15, 1 - 1e-15)
            out["log_loss"] = _ok("log_loss", skm.log_loss(y_bin, clipped, labels=[0, 1]))
            out["brier"] = _ok("brier", skm.brier_score_loss(y_bin, p_pos))
            out["calibration_error"] = _ok(
                "calibration_error", expected_calibration_error(y_bin, p_pos)
            )
        else:
            if proba.ndim != 2 or proba.shape[1] != len(labs):
                raise ValueError("multiclass y_proba must have one column per label")
            if len(present) < 2:
                out["roc_auc"] = _undefined("roc_auc", "only one class present in y_true")
            elif present != set(labs):
                out["roc_auc"] = _undefined("roc_auc", "not every class is present in y_true")
            else:
                out["roc_auc"] = _ok(
                    "roc_auc", skm.roc_auc_score(yt, proba, multi_class="ovr", labels=labs)
                )
            out["log_loss"] = _ok(
                "log_loss", skm.log_loss(yt, np.clip(proba, 1e-15, 1), labels=labs)
            )
            conf = proba.max(axis=1)
            correct = (np.asarray(labs, dtype=object)[proba.argmax(axis=1)] == yt).astype(float)
            out["calibration_error"] = _ok(
                "calibration_error", expected_calibration_error(correct, conf)
            )

    cm = skm.confusion_matrix(yt, yp, labels=labs)
    return {
        "n": n,
        "available": True,
        "task": "binary" if binary else "multiclass",
        "labels": [str(x) for x in labs],
        "class_distribution": {
            str(k): int(v) for k, v in zip(*np.unique(yt, return_counts=True), strict=True)
        },
        "confusion_matrix": cm.tolist(),
        "metrics": {k: v.to_dict() for k, v in out.items()},
    }


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    yt, yp = _validate_pair(y_true, y_pred)
    yt, yp = yt.astype(float), yp.astype(float)
    if np.any(~np.isfinite(yt)) or np.any(~np.isfinite(yp)):
        raise ValueError("regression targets and predictions must be finite")
    n = len(yt)
    if n == 0:
        return {"n": 0, "metrics": {}, "available": False, "reason": "no labelled rows"}
    resid = yt - yp
    mse = float(np.mean(resid**2))
    out: dict[str, MetricValue] = {
        "mae": _ok("mae", np.mean(np.abs(resid))),
        "mse": _ok("mse", mse),
        "rmse": _ok("rmse", np.sqrt(mse)),
        "median_absolute_error": _ok("median_absolute_error", np.median(np.abs(resid))),
    }
    if n < 2 or np.var(yt) == 0:
        out["r2"] = _undefined("r2", "target has zero variance or fewer than two rows")
    else:
        out["r2"] = _ok("r2", skm.r2_score(yt, yp))
    if np.any(np.abs(yt) < 1e-12):
        out["mape"] = _undefined("mape", "targets contain zeros; MAPE undefined")
    else:
        out["mape"] = _ok("mape", np.mean(np.abs(resid / yt)))
    qs = np.quantile(resid, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "n": n,
        "available": True,
        "task": "regression",
        "metrics": {k: v.to_dict() for k, v in out.items()},
        "residuals": {
            "mean": float(resid.mean()),
            "std": float(resid.std(ddof=1)) if n > 1 else 0.0,
            "quantiles": dict(
                zip(["p05", "p25", "p50", "p75", "p95"], map(float, qs), strict=True)
            ),
        },
    }


def metric_value(report: dict[str, Any], name: str) -> float | None:
    m = report.get("metrics", {}).get(name)
    return None if m is None else m["value"]


HIGHER_IS_BETTER = {
    "accuracy": True,
    "precision": True,
    "recall": True,
    "f1": True,
    "balanced_accuracy": True,
    "roc_auc": True,
    "pr_auc": True,
    "r2": True,
    "log_loss": False,
    "brier": False,
    "calibration_error": False,
    "mae": False,
    "mse": False,
    "rmse": False,
    "mape": False,
    "median_absolute_error": False,
}
