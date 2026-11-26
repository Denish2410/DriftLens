"""Controlled input perturbations.

Every perturbation takes a DataFrame, the affected features, a severity in
[0, 1] (scalar, or one value per row for streaming patterns) and a seeded
generator, and returns a *new* DataFrame; the input is never modified.

Each perturbation declares a ``label_policy`` describing whether existing
labels remain valid after it is applied:

* ``preserved`` - measurement corruption (noise, missing values, unit errors):
  the underlying entity is unchanged, so its true label is assumed unchanged.
* ``resampled`` - rows are re-weighted/resampled, never altered: labels stay real.
* ``requires_oracle`` - the inputs describe a different population; the old
  labels no longer apply and performance can only be measured if a
  ground-truth oracle can relabel the rows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

LabelPolicy = Literal["preserved", "resampled", "requires_oracle"]
Severity = float | np.ndarray


@dataclass(frozen=True)
class PerturbationSpec:
    name: str
    applies_to: Literal["numerical", "categorical", "any", "target"]
    label_policy: LabelPolicy
    supports_row_severity: bool
    description: str
    fn: Callable[..., pd.DataFrame]


def _sev(severity: Severity, n: int) -> np.ndarray:
    s = np.broadcast_to(np.asarray(severity, dtype=float), (n,)).copy()
    if np.any((s < 0) | (s > 1)) or np.any(~np.isfinite(s)):
        raise ValueError("severity must lie in [0, 1]")
    return s


def _numeric_cols(df: pd.DataFrame, features: list[str]) -> list[str]:
    bad = [f for f in features if f not in df.columns]
    if bad:
        raise KeyError(f"unknown features: {bad}")
    return [f for f in features if pd.api.types.is_numeric_dtype(df[f])]


def _std(x: pd.Series) -> float:
    s = float(x.std())
    return s if np.isfinite(s) and s > 0 else 1.0


def mean_shift(
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    max_std: float = 3.0,
) -> pd.DataFrame:
    out, s = df.copy(), _sev(severity, len(df))
    for f in _numeric_cols(df, features):
        out[f] = df[f] + s * max_std * _std(df[f])
    return out


def variance_shift(
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    max_factor: float = 3.0,
) -> pd.DataFrame:
    out, s = df.copy(), _sev(severity, len(df))
    for f in _numeric_cols(df, features):
        mu = df[f].mean()
        out[f] = mu + (df[f] - mu) * (1 + s * (max_factor - 1))
    return out


def gaussian_noise(
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    max_std: float = 2.0,
) -> pd.DataFrame:
    out, s = df.copy(), _sev(severity, len(df))
    for f in _numeric_cols(df, features):
        out[f] = df[f] + rng.normal(0, 1, len(df)) * s * max_std * _std(df[f])
    return out


def scaling_change(
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    max_factor: float = 10.0,
) -> pd.DataFrame:
    """Unit / scaling errors, e.g. a pipeline starts sending cents instead of dollars."""
    out, s = df.copy(), _sev(severity, len(df))
    for f in _numeric_cols(df, features):
        out[f] = df[f] * (1 + s * (max_factor - 1))
    return out


def missing_injection(
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    max_rate: float = 0.9,
) -> pd.DataFrame:
    out, s = df.copy(), _sev(severity, len(df))
    for f in features:
        if f not in df.columns:
            raise KeyError(f"unknown feature {f!r}")
        mask = rng.random(len(df)) < s * max_rate
        out[f] = out[f].astype(object if not pd.api.types.is_numeric_dtype(df[f]) else float)
        out.loc[mask, f] = np.nan
    return out


def outlier_injection(
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    max_rate: float = 0.3,
    magnitude_std: float = 8.0,
) -> pd.DataFrame:
    out, s = df.copy(), _sev(severity, len(df))
    for f in _numeric_cols(df, features):
        mask = rng.random(len(df)) < s * max_rate
        sign = rng.choice([-1.0, 1.0], len(df))
        out[f] = out[f].astype(float)
        out.loc[mask, f] = (df[f] + sign * magnitude_std * _std(df[f]))[mask]
    return out


def unseen_category_injection(
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    max_rate: float = 0.5,
    category_value: str = "__unseen__",
) -> pd.DataFrame:
    out, s = df.copy(), _sev(severity, len(df))
    for f in features:
        if f not in df.columns:
            raise KeyError(f"unknown feature {f!r}")
        mask = rng.random(len(df)) < s * max_rate
        out[f] = out[f].astype(object)
        out.loc[mask, f] = category_value
    return out


def correlation_change(
    df: pd.DataFrame, features: list[str], severity: Severity, rng: np.random.Generator
) -> pd.DataFrame:
    """Shuffle a severity-sized fraction of each feature independently.

    Marginal distributions are preserved exactly; joint structure (correlations
    with other features and with the target) is weakened.
    """
    out, s = df.copy(), _sev(severity, len(df))
    for f in features:
        if f not in df.columns:
            raise KeyError(f"unknown feature {f!r}")
        mask = np.flatnonzero(rng.random(len(df)) < s)
        if len(mask) > 1:
            out.loc[out.index[mask], f] = df[f].to_numpy()[rng.permutation(mask)]
    return out


def _resample_to_shares(
    df: pd.DataFrame, column: str, shares: dict[Any, float], rng: np.random.Generator
) -> pd.DataFrame:
    n = len(df)
    groups = {k: np.flatnonzero(df[column].to_numpy() == k) for k in shares}
    idx = []
    for k, share in shares.items():
        pool = groups[k]
        if len(pool) == 0:
            continue
        idx.append(rng.choice(pool, size=round(share * n), replace=True))
    return (
        df.iloc[np.concatenate(idx)]
        .sample(frac=1.0, random_state=int(rng.integers(2**31)))
        .reset_index(drop=True)
    )


def category_frequency_shift(
    df: pd.DataFrame,
    features: list[str],
    severity: float,
    rng: np.random.Generator,
    target_category: Any = None,
) -> pd.DataFrame:
    """Resample rows so that ``severity`` of the remaining mass moves to one category."""
    if np.ndim(severity) != 0:
        raise ValueError("category_frequency_shift needs a scalar severity")
    s = float(_sev(severity, 1)[0])
    out = df
    for f in features:
        shares = out[f].value_counts(normalize=True)
        tgt = shares.index[-1] if target_category is None else target_category
        if tgt not in shares.index:
            raise ValueError(f"target category {tgt!r} not present in {f!r}")
        new = {k: v * (1 - s) for k, v in shares.items()}
        new[tgt] += s
        out = _resample_to_shares(out, f, new, rng)
    return out


def class_prevalence_shift(
    df: pd.DataFrame,
    features: list[str],
    severity: float,
    rng: np.random.Generator,
    target: str = "",
    positive: Any = 1,
    max_prevalence: float = 0.5,
) -> pd.DataFrame:
    """Resample rows so positive prevalence moves from its base rate toward ``max_prevalence``."""
    if not target or target not in df.columns:
        raise ValueError("class_prevalence_shift needs the target column name")
    if np.ndim(severity) != 0:
        raise ValueError("class_prevalence_shift needs a scalar severity")
    s = float(_sev(severity, 1)[0])
    base = float((df[target] == positive).mean())
    if base in (0.0, 1.0):
        raise ValueError("both classes must be present to shift prevalence")
    p = base + s * (max_prevalence - base)
    labels = df[target].unique().tolist()
    shares = {k: (p if k == positive else (1 - p) / (len(labels) - 1)) for k in labels}
    return _resample_to_shares(df, target, shares, rng)


PERTURBATIONS: dict[str, PerturbationSpec] = {
    spec.name: spec
    for spec in (
        PerturbationSpec(
            "mean_shift",
            "numerical",
            "requires_oracle",
            True,
            "Shift feature means by up to 3 standard deviations.",
            mean_shift,
        ),
        PerturbationSpec(
            "variance_shift",
            "numerical",
            "requires_oracle",
            True,
            "Inflate spread around the mean by up to 3x.",
            variance_shift,
        ),
        PerturbationSpec(
            "gaussian_noise",
            "numerical",
            "preserved",
            True,
            "Additive measurement noise up to 2 standard deviations.",
            gaussian_noise,
        ),
        PerturbationSpec(
            "scaling_change",
            "numerical",
            "preserved",
            True,
            "Unit/scale errors up to 10x.",
            scaling_change,
        ),
        PerturbationSpec(
            "missing_injection",
            "any",
            "preserved",
            True,
            "Randomly blank up to 90% of values.",
            missing_injection,
        ),
        PerturbationSpec(
            "outlier_injection",
            "numerical",
            "preserved",
            True,
            "Replace up to 30% of values with +/-8 std outliers.",
            outlier_injection,
        ),
        PerturbationSpec(
            "unseen_category_injection",
            "categorical",
            "preserved",
            True,
            "Replace up to 50% of values with a never-seen category.",
            unseen_category_injection,
        ),
        PerturbationSpec(
            "correlation_change",
            "any",
            "requires_oracle",
            True,
            "Partially shuffle features, breaking joint structure.",
            correlation_change,
        ),
        PerturbationSpec(
            "category_frequency_shift",
            "categorical",
            "resampled",
            False,
            "Resample rows to move mass to one category.",
            category_frequency_shift,
        ),
        PerturbationSpec(
            "class_prevalence_shift",
            "target",
            "resampled",
            False,
            "Resample rows to change positive-class prevalence.",
            class_prevalence_shift,
        ),
    )
}


def apply_perturbation(
    name: str,
    df: pd.DataFrame,
    features: list[str],
    severity: Severity,
    rng: np.random.Generator,
    **params: Any,
) -> pd.DataFrame:
    try:
        spec = PERTURBATIONS[name]
    except KeyError as exc:
        raise KeyError(f"unknown perturbation {name!r}; available {sorted(PERTURBATIONS)}") from exc
    if np.ndim(severity) and not spec.supports_row_severity:
        raise ValueError(f"{name} does not support per-row severity")
    return spec.fn(df, features, severity, rng, **params)
