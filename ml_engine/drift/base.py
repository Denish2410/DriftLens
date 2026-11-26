"""Shared contracts for every drift detector.

Each detector returns a :class:`DriftResult` that exposes the detector name and
version, the statistic, the threshold it was compared against, the p-value
(only for genuine hypothesis tests), sample sizes, the decision, timing and a
human-readable interpretation. Distance-based detectors never report p-values.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd


class DataKind(StrEnum):
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    MULTIVARIATE = "multivariate"
    STREAM = "stream"


class DecisionBasis(StrEnum):
    P_VALUE = "p_value"  # drift if p_value < threshold (alpha)
    SCORE = "score"  # drift if statistic > threshold


class ResultStatus(StrEnum):
    OK = "ok"
    INSUFFICIENT_DATA = "insufficient_data"
    NOT_APPLICABLE = "not_applicable"


class DetectorInputError(ValueError):
    """Raised when inputs are structurally invalid (wrong type, wrong shape)."""


@dataclass(frozen=True)
class DriftResult:
    detector: str
    detector_version: str
    feature: str | None
    data_kind: str
    decision_basis: str
    statistic: float | None
    threshold: float
    p_value: float | None
    drift_detected: bool
    reference_size: int
    current_size: int
    status: str = ResultStatus.OK
    effect_size: float | None = None
    duration_ms: float = 0.0
    interpretation: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DetectorInfo:
    name: str
    version: str
    data_kind: DataKind
    decision_basis: DecisionBasis
    default_threshold: float
    min_samples: int
    description: str
    input_requirements: str


def clean_numeric(values: Any) -> tuple[np.ndarray, dict[str, int]]:
    """Convert to a 1-D float array and drop missing / infinite values.

    Returns the cleaned array and counts of what was removed so callers can
    report it instead of silently discarding data.
    """
    try:
        arr = np.asarray(
            pd.to_numeric(pd.Series(values).reset_index(drop=True), errors="raise"), dtype=float
        )
    except (ValueError, TypeError) as exc:
        raise DetectorInputError(f"values are not numeric: {exc}") from exc
    if arr.ndim != 1:
        raise DetectorInputError("expected a one-dimensional sequence")
    nan_mask = np.isnan(arr)
    inf_mask = np.isinf(arr)
    cleaned = arr[~(nan_mask | inf_mask)]
    return cleaned, {
        "missing_removed": int(nan_mask.sum()),
        "infinite_removed": int(inf_mask.sum()),
    }


def clean_categorical(values: Any) -> tuple[pd.Series, dict[str, int]]:
    """Convert to a string series and drop missing values."""
    series = pd.Series(values).reset_index(drop=True)
    missing = series.isna()
    cleaned = series[~missing].astype(str)
    return cleaned, {"missing_removed": int(missing.sum())}


class BaseDetector(ABC):
    """Two-sample (reference vs current) drift detector."""

    info: DetectorInfo

    def __init__(self, threshold: float | None = None, min_samples: int | None = None) -> None:
        self.threshold = float(self.info.default_threshold if threshold is None else threshold)
        self.min_samples = int(self.info.min_samples if min_samples is None else min_samples)
        if self.info.decision_basis == DecisionBasis.P_VALUE and not 0 < self.threshold < 1:
            raise ValueError("alpha threshold must lie strictly between 0 and 1")
        if self.threshold < 0:
            raise ValueError("threshold must be non-negative")
        if self.min_samples < 1:
            raise ValueError("min_samples must be at least 1")

    @property
    def name(self) -> str:
        return self.info.name

    # -- subclass hooks -------------------------------------------------
    @abstractmethod
    def _prepare(self, values: Any) -> tuple[Any, dict[str, int]]:
        """Clean one sample; return (cleaned, removal_counts)."""

    @abstractmethod
    def _compute(self, reference: Any, current: Any) -> tuple[float, float | None, dict[str, Any]]:
        """Return (statistic, p_value_or_None, extra_details)."""

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float | None:
        return None

    # -- public API -----------------------------------------------------
    def detect(self, reference: Any, current: Any, feature: str | None = None) -> DriftResult:
        start = time.perf_counter()
        ref, ref_removed = self._prepare(reference)
        cur, cur_removed = self._prepare(current)
        details: dict[str, Any] = {"reference_removed": ref_removed, "current_removed": cur_removed}
        n_ref, n_cur = len(ref), len(cur)

        if n_ref < self.min_samples or n_cur < self.min_samples:
            return self._result(
                feature,
                None,
                None,
                False,
                n_ref,
                n_cur,
                start,
                status=ResultStatus.INSUFFICIENT_DATA,
                interpretation=(
                    f"Not evaluated: need at least {self.min_samples} valid values per sample "
                    f"(reference={n_ref}, current={n_cur})."
                ),
                details=details,
            )

        statistic, p_value, extra = self._compute(ref, cur)
        details.update(extra)
        if extra.get("not_applicable"):
            return self._result(
                feature,
                statistic,
                p_value,
                False,
                n_ref,
                n_cur,
                start,
                status=ResultStatus.NOT_APPLICABLE,
                interpretation=str(extra.get("reason", "Detector assumptions not satisfied.")),
                details=details,
            )
        if self.info.decision_basis == DecisionBasis.P_VALUE:
            assert p_value is not None
            drift = bool(p_value < self.threshold)
        else:
            drift = bool(statistic > self.threshold)
        effect = extra.get("effect_size")
        if effect is None:
            effect = self._effect_size(ref, cur, statistic)
        return self._result(
            feature,
            statistic,
            p_value,
            drift,
            n_ref,
            n_cur,
            start,
            effect_size=effect,
            interpretation=self._interpret(statistic, p_value, drift),
            details=details,
        )

    def _interpret(self, statistic: float, p_value: float | None, drift: bool) -> str:
        if self.info.decision_basis == DecisionBasis.P_VALUE:
            verdict = "rejects" if drift else "does not reject"
            return (
                f"{self.info.name} {verdict} the hypothesis that both samples share a distribution "
                f"(p={p_value:.4g}, alpha={self.threshold:g}). Statistical significance is not "
                "the same as practical importance; check the effect size."
            )
        cmp = "exceeds" if drift else "is within"
        return f"{self.info.name} score {statistic:.4g} {cmp} the threshold {self.threshold:g}."

    def _result(
        self,
        feature: str | None,
        statistic: float | None,
        p_value: float | None,
        drift: bool,
        n_ref: int,
        n_cur: int,
        start: float,
        *,
        status: str = ResultStatus.OK,
        effect_size: float | None = None,
        interpretation: str = "",
        details: dict[str, Any] | None = None,
    ) -> DriftResult:
        return DriftResult(
            detector=self.info.name,
            detector_version=self.info.version,
            feature=feature,
            data_kind=str(self.info.data_kind),
            decision_basis=str(self.info.decision_basis),
            statistic=None if statistic is None else float(statistic),
            threshold=self.threshold,
            p_value=None if p_value is None else float(p_value),
            drift_detected=drift,
            reference_size=n_ref,
            current_size=n_cur,
            status=str(status),
            effect_size=effect_size,
            duration_ms=(time.perf_counter() - start) * 1000.0,
            interpretation=interpretation,
            details=details or {},
        )


class NumericalDetector(BaseDetector):
    def _prepare(self, values: Any) -> tuple[np.ndarray, dict[str, int]]:
        return clean_numeric(values)


class CategoricalDetector(BaseDetector):
    def _prepare(self, values: Any) -> tuple[pd.Series, dict[str, int]]:
        return clean_categorical(values)


def category_distributions(
    reference: pd.Series, current: pd.Series
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aligned category counts and proportions over the union of categories."""
    categories = sorted(set(reference.unique()) | set(current.unique()))
    ref_counts = reference.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = current.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    return (
        categories,
        ref_counts,
        cur_counts,
        ref_counts / ref_counts.sum(),
        cur_counts / cur_counts.sum(),
    )


def shared_histograms(
    reference: np.ndarray, current: np.ndarray, bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Histogram both samples on common edges spanning their joint range."""
    lo = float(min(reference.min(), current.min()))
    hi = float(max(reference.max(), current.max()))
    if hi == lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    p, _ = np.histogram(reference, bins=edges)
    q, _ = np.histogram(current, bins=edges)
    return p / p.sum(), q / q.sum(), edges
