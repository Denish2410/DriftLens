"""Failure boundary estimation from measured robustness curves.

Given the mean metric at each tested severity, find every interval
[s_i, s_{i+1}] where the requirement changes from satisfied to violated (or
back). The first downward crossing is the *observed* failure boundary: it lies
somewhere between the last passing and the first failing tested severity.
Results are empirical for the tested grid, dataset and scenario only - never a
universal guarantee. Non-monotonic curves and multiple crossings are reported
explicitly. When confidence intervals are available a conservative boundary
uses the pessimistic CI bound.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_engine.performance.metrics import HIGHER_IS_BETTER

CAVEAT = (
    "Boundary observed on the tested severity grid, dataset and scenario only; "
    "it is not a guarantee for other conditions."
)


def _passes(value: float, threshold: float, higher: bool) -> bool:
    return value >= threshold if higher else value <= threshold


def _interpolate(s0: float, v0: float, s1: float, v1: float, thr: float) -> float | None:
    if v1 == v0:
        return None
    return float(s0 + (thr - v0) * (s1 - s0) / (v1 - v0))


def estimate_boundary(
    severities: list[float],
    values: list[float | None],
    threshold: float,
    metric: str,
    pessimistic_values: list[float | None] | None = None,
) -> dict[str, Any]:
    if len(severities) != len(values):
        raise ValueError("severities and values must align")
    higher = HIGHER_IS_BETTER.get(metric, True)
    pts = sorted((s, v) for s, v in zip(severities, values, strict=True) if v is not None)
    missing = [s for s, v in zip(severities, values, strict=True) if v is None]
    if len(pts) == 0:
        return {
            "status": "unavailable",
            "reason": "no measured points",
            "missing_severities": missing,
            "caveat": CAVEAT,
        }

    s = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts])
    ok = np.array([_passes(x, threshold, higher) for x in v])
    crossings = []
    for i in range(len(pts) - 1):
        if ok[i] != ok[i + 1]:
            crossings.append(
                {
                    "from_severity": float(s[i]),
                    "to_severity": float(s[i + 1]),
                    "direction": "fails" if ok[i] else "recovers",
                    "interpolated_severity": _interpolate(
                        s[i], v[i], s[i + 1], v[i + 1], threshold
                    ),
                }
            )
    diffs = np.diff(v) if higher else -np.diff(v)
    non_monotonic = bool(np.any(diffs > 1e-12))  # metric improved as severity increased

    if not ok[0]:
        status, interval = "fails_at_baseline", None
    elif ok.all():
        status, interval = "no_failure_observed", None
    else:
        first = next(c for c in crossings if c["direction"] == "fails")
        status, interval = "boundary_found", [first["from_severity"], first["to_severity"]]

    result = {
        "status": status,
        "metric": metric,
        "threshold": threshold,
        "higher_is_better": higher,
        "boundary_interval": interval,
        "max_passing_severity": float(s[ok].max()) if ok.any() else None,
        "min_failing_severity": float(s[~ok].min()) if (~ok).any() else None,
        "crossings": crossings,
        "multiple_crossings": len(crossings) > 1,
        "non_monotonic": non_monotonic,
        "tested_severities": [float(x) for x in s],
        "missing_severities": missing,
        "caveat": CAVEAT,
    }
    if pessimistic_values is not None:
        cons = estimate_boundary(severities, pessimistic_values, threshold, metric)
        result["conservative_interval"] = cons.get("boundary_interval")
        result["conservative_status"] = cons.get("status")
    return result


def boundaries_from_aggregates(
    aggregates: list[dict[str, Any]], threshold: float, metric: str
) -> dict[str, dict[str, Any]]:
    higher = HIGHER_IS_BETTER.get(metric, True)
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in aggregates:
        by_scenario.setdefault(row["scenario"], []).append(row)
    out = {}
    for scenario, rows in by_scenario.items():
        rows = sorted(rows, key=lambda r: r["severity"])
        pess = [r["ci95_low"] if higher else r["ci95_high"] for r in rows]
        has_ci = any(p is not None for p in pess)
        out[scenario] = estimate_boundary(
            [r["severity"] for r in rows],
            [r["metric_mean"] for r in rows],
            threshold,
            metric,
            pessimistic_values=[
                p if p is not None else r["metric_mean"] for p, r in zip(pess, rows, strict=True)
            ]
            if has_ci
            else None,
        )
    return out
