"""Wasserstein-1 (earth mover's) distance for numerical features.

W1 = integral |F_ref(x) - F_cur(x)| dx, in the feature's own units. To make a
single threshold meaningful across features we divide by the reference
standard deviation (falling back to the raw distance when the reference
is constant). No p-value is produced.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ml_engine.drift.base import DataKind, DecisionBasis, DetectorInfo, NumericalDetector


class WassersteinDetector(NumericalDetector):
    info = DetectorInfo(
        name="wasserstein",
        version="1.0.0",
        data_kind=DataKind.NUMERICAL,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.1,
        min_samples=20,
        description="Wasserstein-1 distance normalised by the reference standard deviation.",
        input_requirements="Two numerical samples; >=20 values each.",
    )

    def _compute(
        self, reference: np.ndarray, current: np.ndarray
    ) -> tuple[float, None, dict[str, Any]]:
        raw = float(stats.wasserstein_distance(reference, current))
        scale = float(np.std(reference, ddof=1)) if len(reference) > 1 else 0.0
        normalised = scale > 0 and np.isfinite(scale)
        score = raw / scale if normalised else raw
        return (
            score,
            None,
            {
                "raw_distance": raw,
                "reference_std": scale,
                "normalised": bool(normalised),
            },
        )

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)
