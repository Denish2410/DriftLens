"""Total variation distance between categorical distributions.

TVD(P, Q) = 1/2 * sum_i |p_i - q_i|, in [0, 1]; the largest possible difference
in probability that the two distributions assign to any set of categories.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_engine.drift.base import (
    CategoricalDetector,
    DataKind,
    DecisionBasis,
    DetectorInfo,
    category_distributions,
)


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


class TotalVariationDetector(CategoricalDetector):
    info = DetectorInfo(
        name="total_variation",
        version="1.0.0",
        data_kind=DataKind.CATEGORICAL,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.1,
        min_samples=30,
        description="Total variation distance between category proportions.",
        input_requirements="Two categorical samples; >=30 values each.",
    )

    def _compute(
        self, reference: pd.Series, current: pd.Series
    ) -> tuple[float, None, dict[str, Any]]:
        cats, _, _, p, q = category_distributions(reference, current)
        diff = q - p
        order = np.argsort(-np.abs(diff))[:10]
        return (
            total_variation_distance(p, q),
            None,
            {
                "largest_changes": [
                    {
                        "category": cats[i],
                        "reference": float(p[i]),
                        "current": float(q[i]),
                        "change": float(diff[i]),
                    }
                    for i in order
                ]
            },
        )

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)
