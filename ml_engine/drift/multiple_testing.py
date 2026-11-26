"""Multiple-hypothesis correction for per-feature drift tests.

Testing many features at alpha = 0.05 inflates false alarms. We provide
Bonferroni (controls the family-wise error rate) and Benjamini-Hochberg
(controls the false discovery rate, the default). Inputs with ``None`` (tests
that produced no p-value) are passed through as ``None``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

METHODS = ("none", "bonferroni", "benjamini_hochberg")


def adjust_p_values(
    p_values: Sequence[float | None], method: str = "benjamini_hochberg"
) -> list[float | None]:
    if method not in METHODS:
        raise ValueError(f"unknown correction method {method!r}; choose from {METHODS}")
    idx = [i for i, p in enumerate(p_values) if p is not None]
    out: list[float | None] = [None] * len(p_values)
    if not idx:
        return out
    p = np.array([p_values[i] for i in idx], dtype=float)
    if np.any((p < 0) | (p > 1) | np.isnan(p)):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(p)
    if method == "none":
        adj = p
    elif method == "bonferroni":
        adj = np.minimum(p * m, 1.0)
    else:
        order = np.argsort(p)
        ranked = p[order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]  # enforce monotonicity
        adj = np.empty(m)
        adj[order] = np.minimum(ranked, 1.0)
    for j, i in enumerate(idx):
        out[i] = float(adj[j])
    return out
