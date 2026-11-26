"""Population Stability Index (PSI).

PSI = sum_i (q_i - p_i) * ln(q_i / p_i), with bins defined by reference
quantiles. Empty bins are smoothed with a small epsilon to keep the logarithm
finite. Conventional reading: < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant.
PSI is a distance-style score and has no p-value.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_engine.drift.base import DataKind, DecisionBasis, DetectorInfo, NumericalDetector

EPSILON = 1e-6


def reference_quantile_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Bin edges at reference quantiles; collapses duplicates for discrete data."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant reference column
        # Three bins: below, exactly at, and above the constant value.
        v = float(edges[0])
        return np.array([-np.inf, v, np.nextafter(v, np.inf), np.inf])
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, bins: int = 10
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    edges = reference_quantile_edges(reference, bins)
    p = np.histogram(reference, bins=edges)[0].astype(float)
    q = np.histogram(current, bins=edges)[0].astype(float)
    p = np.clip(p / p.sum(), EPSILON, None)
    q = np.clip(q / q.sum(), EPSILON, None)
    psi = float(np.sum((q - p) * np.log(q / p)))
    return max(psi, 0.0), edges, p, q


class PSIDetector(NumericalDetector):
    info = DetectorInfo(
        name="psi",
        version="1.0.0",
        data_kind=DataKind.NUMERICAL,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.2,
        min_samples=50,
        description="Population Stability Index over reference-quantile bins.",
        input_requirements="Two numerical samples; >=50 values each for stable bin estimates.",
    )

    def __init__(
        self, threshold: float | None = None, min_samples: int | None = None, bins: int = 10
    ) -> None:
        super().__init__(threshold, min_samples)
        if bins < 2:
            raise ValueError("bins must be >= 2")
        self.bins = bins

    def _compute(
        self, reference: np.ndarray, current: np.ndarray
    ) -> tuple[float, None, dict[str, Any]]:
        psi, edges, p, q = population_stability_index(reference, current, self.bins)
        band = "stable" if psi < 0.1 else "moderate shift" if psi < 0.2 else "significant shift"
        return (
            psi,
            None,
            {
                "bins_used": len(edges) - 1,
                "band": band,
                "reference_proportions": p.round(6).tolist(),
                "current_proportions": q.round(6).tolist(),
            },
        )

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)
