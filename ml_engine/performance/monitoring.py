"""Time-windowed, subgroup and reference-comparison performance monitoring.

Rows without ground truth are excluded from measured metrics and counted
separately, so delayed labels never produce fabricated accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ml_engine.performance.metrics import (
    HIGHER_IS_BETTER,
    classification_metrics,
    metric_value,
    regression_metrics,
)

Task = Literal["binary_classification", "multiclass_classification", "regression"]


@dataclass(frozen=True)
class EvalColumns:
    target: str
    prediction: str
    probability: str | list[str] | None = None
    timestamp: str | None = None


def evaluate_frame(
    df: pd.DataFrame,
    task: Task,
    cols: EvalColumns,
    positive_label: Any = 1,
    labels: list[Any] | None = None,
) -> dict[str, Any]:
    labelled = df[df[cols.target].notna()]
    meta = {
        "rows": len(df),
        "labelled_rows": len(labelled),
        "unlabelled_rows": int(len(df) - len(labelled)),
    }
    if labelled.empty:
        return {
            **meta,
            "available": False,
            "reason": "No ground-truth labels available; measured performance unavailable.",
            "metrics": {},
        }
    if task == "regression":
        rep = regression_metrics(labelled[cols.target], labelled[cols.prediction])
    else:
        proba = None
        if isinstance(cols.probability, list) or cols.probability:
            proba = labelled[cols.probability].to_numpy(float)
        rep = classification_metrics(
            labelled[cols.target],
            labelled[cols.prediction],
            proba,
            labels=labels,
            positive_label=positive_label,
        )
    return {**meta, **rep}


def windowed_performance(
    df: pd.DataFrame,
    task: Task,
    cols: EvalColumns,
    freq: str = "1D",
    min_labelled: int = 30,
    **kw: Any,
) -> list[dict[str, Any]]:
    if not cols.timestamp:
        raise ValueError("windowed evaluation requires a timestamp column")
    ts = pd.to_datetime(df[cols.timestamp], utc=True, errors="coerce", format="mixed")
    if ts.isna().all():
        raise ValueError("timestamp column could not be parsed")
    frame = df.assign(_ts=ts).dropna(subset=["_ts"])
    windows = []
    for start, part in frame.groupby(pd.Grouper(key="_ts", freq=freq)):
        if part.empty:
            continue
        res = evaluate_frame(part.drop(columns="_ts"), task, cols, **kw)
        if res.get("labelled_rows", 0) < min_labelled and res.get("available"):
            res = {**res, "low_sample_warning": f"fewer than {min_labelled} labelled rows"}
        windows.append({"window_start": start.isoformat(), "freq": freq, **res})
    return windows


def subgroup_performance(
    df: pd.DataFrame,
    task: Task,
    cols: EvalColumns,
    group_column: str,
    min_rows: int = 30,
    max_groups: int = 50,
    **kw: Any,
) -> list[dict[str, Any]]:
    out = []
    counts = df[group_column].astype(str).value_counts()
    for group in counts.index[:max_groups]:
        part = df[df[group_column].astype(str) == group]
        res = evaluate_frame(part, task, cols, **kw)
        res["group"] = group
        res["sufficient_sample"] = res.get("labelled_rows", 0) >= min_rows
        out.append(res)
    return out


def compare_to_reference(
    reference: dict[str, Any], current: dict[str, Any], thresholds: dict[str, float]
) -> list[dict[str, Any]]:
    """Compare metrics; ``thresholds`` maps metric -> max tolerated relative degradation."""
    findings = []
    for name, tol in thresholds.items():
        ref_v, cur_v = metric_value(reference, name), metric_value(current, name)
        if ref_v is None or cur_v is None:
            findings.append(
                {
                    "metric": name,
                    "status": "unavailable",
                    "reference": ref_v,
                    "current": cur_v,
                    "degraded": None,
                }
            )
            continue
        higher = HIGHER_IS_BETTER.get(name, True)
        delta = cur_v - ref_v
        worsening = -delta if higher else delta
        rel = worsening / abs(ref_v) if ref_v != 0 else (np.inf if worsening > 0 else 0.0)
        findings.append(
            {
                "metric": name,
                "status": "ok",
                "reference": ref_v,
                "current": cur_v,
                "absolute_change": delta,
                "relative_degradation": float(rel),
                "tolerance": tol,
                "degraded": bool(rel > tol),
            }
        )
    return findings
