"""Category frequency comparison and unseen-category detection.

``compare_category_frequencies`` reports per-category proportions, absolute
and relative change. ``UnseenCategoryDetector`` flags drift when the share of
current rows carrying categories never observed in the reference exceeds a
threshold; unseen categories often indicate upstream pipeline changes.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ml_engine.drift.base import (
    CategoricalDetector,
    DataKind,
    DecisionBasis,
    DetectorInfo,
    category_distributions,
)

MAX_LISTED = 50


def compare_category_frequencies(reference: pd.Series, current: pd.Series) -> list[dict[str, Any]]:
    cats, ref_counts, cur_counts, p, q = category_distributions(
        reference.dropna().astype(str), current.dropna().astype(str)
    )
    rows = []
    for i, cat in enumerate(cats):
        rel = None if p[i] == 0 else float((q[i] - p[i]) / p[i])
        rows.append(
            {
                "category": cat,
                "reference_count": int(ref_counts[i]),
                "current_count": int(cur_counts[i]),
                "reference_share": float(p[i]),
                "current_share": float(q[i]),
                "absolute_change": float(q[i] - p[i]),
                "relative_change": rel,
                "unseen_in_reference": bool(ref_counts[i] == 0),
                "missing_in_current": bool(cur_counts[i] == 0),
            }
        )
    rows.sort(key=lambda r: abs(r["absolute_change"]), reverse=True)
    return rows


class UnseenCategoryDetector(CategoricalDetector):
    info = DetectorInfo(
        name="unseen_categories",
        version="1.0.0",
        data_kind=DataKind.CATEGORICAL,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.01,
        min_samples=1,
        description="Share of current rows whose category never appears in the reference.",
        input_requirements="Two categorical samples.",
    )

    def _compute(
        self, reference: pd.Series, current: pd.Series
    ) -> tuple[float, None, dict[str, Any]]:
        known = set(reference.unique())
        unseen_mask = ~current.isin(known)
        unseen = current[unseen_mask].value_counts()
        missing = sorted(known - set(current.unique()))
        return (
            float(unseen_mask.mean()),
            None,
            {
                "unseen_categories": [
                    {"category": str(c), "count": int(n)}
                    for c, n in unseen.head(MAX_LISTED).items()
                ],
                "unseen_category_count": len(unseen),
                "reference_categories_missing_in_current": missing[:MAX_LISTED],
            },
        )

    def _effect_size(self, reference: Any, current: Any, statistic: float) -> float:
        return float(statistic)
