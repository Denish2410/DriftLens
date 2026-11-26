"""Hellinger distance between histogram estimates of two numerical samples.

H(P, Q) = sqrt(1 - sum_i sqrt(p_i q_i)), bounded in [0, 1]. No p-value.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_engine.drift.base import (
    DataKind,
    DecisionBasis,
    DetectorInfo,
    NumericalDetector,
    shared_histograms,
)


def hellinger_distance(p: np.ndarray, q: np.ndarray) -> float:
    bc = float(np.sum(np.sqrt(p * q)))  # Bhattacharyya coefficient
    return float(np.sqrt(max(0.0, 1.0 - min(bc, 1.0))))


class HellingerDetector(NumericalDetector):
    info = DetectorInfo(
        name="hellinger",
        version="1.0.0",
        data_kind=DataKind.NUMERICAL,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.1,
        min_samples=30,
        description="Hellinger distance between shared-edge histograms.",
        input_requirements="Two numerical samples; >=30 values each.",
    )

    def __init__(
        self, threshold: float | None = None, min_samples: int | None = None, bins: int = 20
    ) -> None:
        super().__init__(threshold, min_samples)
        self.bins = bins

    def _compute(
        self, reference: np.ndarray, current: np.ndarray
    ) -> tuple[float, None, dict[str, Any]]:
        p, q, _ = shared_histograms(reference, current, self.bins)
        return hellinger_distance(p, q), None, {"bins": self.bins}

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)
