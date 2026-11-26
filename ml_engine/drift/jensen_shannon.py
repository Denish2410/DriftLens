"""Jensen-Shannon distance for numerical and categorical features.

JSD(P, Q) = 1/2 KL(P || M) + 1/2 KL(Q || M), M = (P + Q) / 2. With base-2
logarithms the divergence lies in [0, 1]; we report the distance sqrt(JSD),
which is a true metric. Numerical features are histogrammed on shared edges.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from ml_engine.drift.base import (
    CategoricalDetector,
    DataKind,
    DecisionBasis,
    DetectorInfo,
    NumericalDetector,
    category_distributions,
    shared_histograms,
)


def js_distance(p: np.ndarray, q: np.ndarray) -> float:
    d = float(jensenshannon(p, q, base=2))
    return 0.0 if not np.isfinite(d) else min(max(d, 0.0), 1.0)


class JensenShannonDetector(NumericalDetector):
    info = DetectorInfo(
        name="jensen_shannon",
        version="1.0.0",
        data_kind=DataKind.NUMERICAL,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.1,
        min_samples=30,
        description="Jensen-Shannon distance between shared-edge histograms.",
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
        return js_distance(p, q), None, {"bins": self.bins}

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)


class CategoricalJensenShannonDetector(CategoricalDetector):
    info = DetectorInfo(
        name="jensen_shannon_categorical",
        version="1.0.0",
        data_kind=DataKind.CATEGORICAL,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.1,
        min_samples=30,
        description="Jensen-Shannon distance between category frequency distributions.",
        input_requirements="Two categorical samples; >=30 values each.",
    )

    def _compute(
        self, reference: pd.Series, current: pd.Series
    ) -> tuple[float, None, dict[str, Any]]:
        cats, _, _, p, q = category_distributions(reference, current)
        return js_distance(p, q), None, {"categories": len(cats)}

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)
