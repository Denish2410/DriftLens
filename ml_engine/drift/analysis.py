"""Dataset-level drift analysis: run detectors per feature and summarise.

For every feature the configured detectors run on reference vs current values.
P-values from genuine hypothesis tests are corrected across all (feature,
test) pairs of the same detector, and the drift decision for those tests is
re-made on the adjusted p-value. A feature is flagged as drifted when a
majority of its evaluated detectors agree (configurable via ``vote``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pandas as pd

from ml_engine.drift.base import DataKind, DecisionBasis, DriftResult, ResultStatus
from ml_engine.drift.multiple_testing import adjust_p_values
from ml_engine.drift.registry import (
    DEFAULT_CATEGORICAL,
    DEFAULT_MULTIVARIATE,
    DEFAULT_NUMERICAL,
    get_detector,
)

Vote = Literal["any", "majority", "all"]


@dataclass
class DriftAnalysisConfig:
    numerical_detectors: tuple[str, ...] = DEFAULT_NUMERICAL
    categorical_detectors: tuple[str, ...] = DEFAULT_CATEGORICAL
    multivariate_detectors: tuple[str, ...] = DEFAULT_MULTIVARIATE
    thresholds: dict[str, float] = field(default_factory=dict)
    correction: str = "benjamini_hochberg"
    vote: Vote = "majority"
    max_categories_numeric: int = (
        0  # numeric columns with <= this many unique values -> categorical
    )
    random_state: int = 0


@dataclass
class FeatureDrift:
    feature: str
    kind: str
    drift_detected: bool
    results: list[DriftResult]
    drift_votes: int
    evaluated: int


@dataclass
class DriftReport:
    features: list[FeatureDrift]
    multivariate: list[DriftResult]
    correction: str
    reference_rows: int
    current_rows: int
    duration_ms: float
    skipped_features: dict[str, str]

    @property
    def drifted_features(self) -> list[str]:
        return [f.feature for f in self.features if f.drift_detected]

    @property
    def share_drifted(self) -> float:
        return len(self.drifted_features) / len(self.features) if self.features else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "features_evaluated": len(self.features),
                "features_drifted": len(self.drifted_features),
                "share_drifted": self.share_drifted,
                "drifted_features": self.drifted_features,
                "reference_rows": self.reference_rows,
                "current_rows": self.current_rows,
                "correction": self.correction,
                "duration_ms": self.duration_ms,
            },
            "features": [
                {
                    "feature": f.feature,
                    "kind": f.kind,
                    "drift_detected": f.drift_detected,
                    "drift_votes": f.drift_votes,
                    "evaluated": f.evaluated,
                    "results": [r.to_dict() for r in f.results],
                }
                for f in self.features
            ],
            "multivariate": [r.to_dict() for r in self.multivariate],
            "skipped_features": self.skipped_features,
        }


def infer_kind(series: pd.Series, max_categories_numeric: int = 0) -> DataKind:
    if pd.api.types.is_bool_dtype(series):
        return DataKind.CATEGORICAL
    if pd.api.types.is_numeric_dtype(series):
        if max_categories_numeric and series.nunique(dropna=True) <= max_categories_numeric:
            return DataKind.CATEGORICAL
        return DataKind.NUMERICAL
    return DataKind.CATEGORICAL


def _decide(votes: int, evaluated: int, vote: Vote) -> bool:
    if evaluated == 0:
        return False
    if vote == "any":
        return votes >= 1
    if vote == "all":
        return votes == evaluated
    return votes > evaluated / 2


def analyze_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str] | None = None,
    config: DriftAnalysisConfig | None = None,
    feature_kinds: dict[str, str] | None = None,
) -> DriftReport:
    cfg = config or DriftAnalysisConfig()
    start = time.perf_counter()
    cols = features or [c for c in reference.columns if c in set(current.columns)]
    skipped: dict[str, str] = {}
    raw: list[tuple[str, str, DriftResult]] = []

    for col in cols:
        if col not in reference.columns or col not in current.columns:
            skipped[col] = "missing from reference or current dataset"
            continue
        kind = (
            DataKind(feature_kinds[col])
            if feature_kinds and col in feature_kinds
            else infer_kind(reference[col], cfg.max_categories_numeric)
        )
        names = cfg.numerical_detectors if kind == DataKind.NUMERICAL else cfg.categorical_detectors
        for name in names:
            det = get_detector(name, threshold=cfg.thresholds.get(name))
            raw.append((col, str(kind), det.detect(reference[col], current[col], feature=col)))

    # multiple-testing correction per detector
    by_detector: dict[str, list[int]] = {}
    for i, (_, _, r) in enumerate(raw):
        if r.decision_basis == DecisionBasis.P_VALUE and r.p_value is not None:
            by_detector.setdefault(r.detector, []).append(i)
    for idxs in by_detector.values():
        adjusted = adjust_p_values([raw[i][2].p_value for i in idxs], cfg.correction)
        for i, adj in zip(idxs, adjusted, strict=True):
            col, kind, r = raw[i]
            details = {**r.details, "raw_p_value": r.p_value, "correction": cfg.correction}
            assert adj is not None
            raw[i] = (
                col,
                kind,
                replace(r, p_value=adj, drift_detected=adj < r.threshold, details=details),
            )

    grouped: dict[str, FeatureDrift] = {}
    for col, kind, r in raw:
        fd = grouped.setdefault(col, FeatureDrift(col, kind, False, [], 0, 0))
        fd.results.append(r)
        if r.status == ResultStatus.OK:
            fd.evaluated += 1
            fd.drift_votes += int(r.drift_detected)
    for fd in grouped.values():
        fd.drift_detected = _decide(fd.drift_votes, fd.evaluated, cfg.vote)

    multivariate = []
    numeric_cols = [c for c in grouped if grouped[c].kind == DataKind.NUMERICAL]
    if len(numeric_cols) >= 2:
        for name in cfg.multivariate_detectors:
            det = get_detector(
                name, threshold=cfg.thresholds.get(name), random_state=cfg.random_state
            )
            multivariate.append(det.detect(reference[numeric_cols], current[numeric_cols]))

    return DriftReport(
        list(grouped.values()),
        multivariate,
        cfg.correction,
        len(reference),
        len(current),
        (time.perf_counter() - start) * 1000.0,
        skipped,
    )
