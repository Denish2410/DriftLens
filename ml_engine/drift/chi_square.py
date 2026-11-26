"""Pearson chi-square test of homogeneity for categorical features.

Builds a 2 x k contingency table (reference vs current counts). The test is
only valid when expected counts are large enough (Cochran's rule: no expected
count below 1 and at least 80% of cells >= 5). Rare categories are first pooled
into a single ``__other__`` bucket; if the rule still fails the result is
reported as not applicable rather than producing an unreliable p-value.
Cramer's V is reported as the effect size.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ml_engine.drift.base import (
    CategoricalDetector,
    DataKind,
    DecisionBasis,
    DetectorInfo,
    category_distributions,
)

OTHER = "__other__"


def cochran_rule_satisfied(expected: np.ndarray) -> bool:
    return bool(expected.min() >= 1 and (expected >= 5).mean() >= 0.8)


def pool_rare_categories(
    table: np.ndarray, categories: list[str], min_expected: float = 5.0
) -> tuple[np.ndarray, list[str]]:
    """Merge columns whose smallest expected count is below ``min_expected``."""
    total = table.sum()
    row_share = table.sum(axis=1, keepdims=True) / total
    expected = row_share * table.sum(axis=0, keepdims=True)
    rare = expected.min(axis=0) < min_expected
    if rare.sum() <= 1:  # pooling a single column changes nothing
        return table, categories
    kept = table[:, ~rare]
    pooled = table[:, rare].sum(axis=1, keepdims=True)
    new_table = np.hstack([kept, pooled]) if kept.size else pooled
    new_cats = [c for c, r in zip(categories, rare, strict=True) if not r] + [OTHER]
    return new_table, new_cats


class ChiSquareDetector(CategoricalDetector):
    info = DetectorInfo(
        name="chi_square",
        version="1.0.0",
        data_kind=DataKind.CATEGORICAL,
        decision_basis=DecisionBasis.P_VALUE,
        default_threshold=0.05,
        min_samples=30,
        description="Pearson chi-square test of homogeneity with rare-category pooling.",
        input_requirements="Two categorical samples; expected counts must satisfy Cochran's rule.",
    )

    def _compute(
        self, reference: pd.Series, current: pd.Series
    ) -> tuple[float, float | None, dict[str, Any]]:
        cats, ref_counts, cur_counts, _, _ = category_distributions(reference, current)
        table = np.vstack([ref_counts, cur_counts])
        table, cats = pool_rare_categories(table, cats)
        if table.shape[1] < 2:
            return (
                0.0,
                None,
                {
                    "not_applicable": True,
                    "reason": "Fewer than two categories after pooling; chi-square is undefined.",
                },
            )
        chi2, p_value, dof, expected = stats.chi2_contingency(table, correction=False)
        if not cochran_rule_satisfied(expected):
            return (
                float(chi2),
                None,
                {
                    "not_applicable": True,
                    "reason": "Expected counts violate Cochran's rule; p-value unreliable.",
                    "min_expected": float(expected.min()),
                },
            )
        n = table.sum()
        cramers_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
        return (
            float(chi2),
            float(p_value),
            {
                "degrees_of_freedom": int(dof),
                "categories_tested": cats,
                "effect_size": cramers_v,
                "effect_size_name": "cramers_v",
                "min_expected": float(expected.min()),
            },
        )
