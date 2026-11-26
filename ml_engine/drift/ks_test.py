"""Two-sample Kolmogorov-Smirnov test for numerical features.

D = sup_x |F_ref(x) - F_cur(x)|. H0: both samples come from the same continuous
distribution. The D statistic doubles as an effect size in [0, 1]. With heavily
tied (discrete) data the test is conservative; this is recorded in details.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ml_engine.drift.base import DataKind, DecisionBasis, DetectorInfo, NumericalDetector


class KSDetector(NumericalDetector):
    info = DetectorInfo(
        name="ks_test",
        version="1.0.0",
        data_kind=DataKind.NUMERICAL,
        decision_basis=DecisionBasis.P_VALUE,
        default_threshold=0.05,
        min_samples=20,
        description="Two-sample Kolmogorov-Smirnov test on empirical CDFs.",
        input_requirements="Two numerical samples; NaN/inf removed; >=20 values each.",
    )

    def _compute(
        self, reference: np.ndarray, current: np.ndarray
    ) -> tuple[float, float, dict[str, Any]]:
        res = stats.ks_2samp(reference, current, alternative="two-sided", method="auto")
        n_unique = len(np.unique(np.concatenate([reference, current])))
        heavy_ties = n_unique < 0.5 * (len(reference) + len(current))
        return (
            float(res.statistic),
            float(res.pvalue),
            {
                "heavy_ties": bool(heavy_ties),
                "statistic_location": float(res.statistic_location),
            },
        )

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)
