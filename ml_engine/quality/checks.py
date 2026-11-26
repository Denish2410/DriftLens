"""Data quality engine: schema inference, profiling and reference-vs-current checks.

Issues are categorised so that pipeline failures (missing columns, type
changes, empty batches) are distinguishable from gradual quality degradation
(rising missing rates, outliers) and from distribution change, which is the
drift engine's job.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

Severity = Literal["info", "low", "medium", "high", "critical"]
Category = Literal["pipeline_failure", "quality_degradation", "schema", "freshness"]


@dataclass(frozen=True)
class QualityIssue:
    check: str
    category: Category
    severity: Severity
    message: str
    column: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def column_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "integer" if pd.api.types.is_integer_dtype(series) else "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series.dropna()
    if len(non_null) and non_null.astype(str).str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.95:
        parsed = pd.to_datetime(non_null, errors="coerce", utc=True, format="mixed")
        if parsed.notna().mean() > 0.95:
            return "datetime"
    return "categorical"


def infer_schema(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    schema = {}
    for col in df.columns:
        s = df[col]
        t = column_type(s)
        entry: dict[str, Any] = {"type": t, "nullable": bool(s.isna().any())}
        if t in ("integer", "float"):
            finite = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(finite):
                entry["min"], entry["max"] = float(finite.min()), float(finite.max())
        elif t in ("categorical", "boolean"):
            vals = s.dropna().astype(str).unique()
            entry["cardinality"] = len(vals)
            if len(vals) <= 200:
                entry["categories"] = sorted(vals.tolist())
        schema[str(col)] = entry
    return schema


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    cols = {}
    for col in df.columns:
        s = df[col]
        t = column_type(s)
        info: dict[str, Any] = {
            "type": t,
            "missing": int(s.isna().sum()),
            "missing_rate": float(s.isna().mean()),
            "unique": int(s.nunique(dropna=True)),
        }
        if t in ("integer", "float"):
            x = pd.to_numeric(s, errors="coerce")
            info["infinite"] = int(np.isinf(x).sum())
            f = x.replace([np.inf, -np.inf], np.nan).dropna()
            if len(f):
                q = f.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
                info.update(
                    mean=float(f.mean()),
                    std=float(f.std()) if len(f) > 1 else 0.0,
                    min=float(f.min()),
                    max=float(f.max()),
                    quantiles={f"p{int(k * 100):02d}": float(v) for k, v in q.items()},
                    zeros=int((f == 0).sum()),
                )
        else:
            top = s.dropna().astype(str).value_counts().head(10)
            info["top_values"] = [{"value": k, "count": int(v)} for k, v in top.items()]
        cols[str(col)] = info
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "column_profiles": cols,
    }


def _iqr_outlier_rate(ref: pd.Series, cur: pd.Series, k: float = 3.0) -> tuple[float, float, float]:
    q1, q3 = ref.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    rate = float(((cur < lo) | (cur > hi)).mean()) if len(cur) else 0.0
    return rate, float(lo), float(hi)


def check_quality(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    schema: dict[str, dict[str, Any]] | None = None,
    timestamp_column: str | None = None,
    max_missing_increase: float = 0.05,
    max_outlier_rate: float = 0.01,
    max_age_hours: float | None = None,
    now: pd.Timestamp | None = None,
) -> dict[str, Any]:
    schema = schema or infer_schema(reference)
    issues: list[QualityIssue] = []

    if current.empty:
        issues.append(
            QualityIssue(
                "empty_batch", "pipeline_failure", "critical", "Current dataset has no rows."
            )
        )
    missing_cols = [c for c in schema if c not in current.columns]
    extra_cols = [c for c in current.columns if c not in schema]
    for c in missing_cols:
        issues.append(
            QualityIssue(
                "missing_column",
                "pipeline_failure",
                "high",
                f"Column '{c}' is missing from the current data.",
                c,
            )
        )
    for c in extra_cols:
        issues.append(
            QualityIssue(
                "unexpected_column",
                "schema",
                "low",
                f"Column '{c}' is not in the reference schema.",
                c,
            )
        )

    for col, spec in schema.items():
        if col not in current.columns or current.empty:
            continue
        s = current[col]
        cur_type = column_type(s)
        numeric_ok = spec["type"] in ("integer", "float") and cur_type in ("integer", "float")
        if cur_type != spec["type"] and not numeric_ok:
            issues.append(
                QualityIssue(
                    "type_changed",
                    "pipeline_failure",
                    "high",
                    f"Column '{col}' changed type from {spec['type']} to {cur_type}.",
                    col,
                    {"expected": spec["type"], "observed": cur_type},
                )
            )
            continue
        ref_missing = float(reference[col].isna().mean()) if col in reference.columns else 0.0
        cur_missing = float(s.isna().mean())
        if cur_missing == 1.0:
            issues.append(
                QualityIssue(
                    "all_missing",
                    "pipeline_failure",
                    "critical",
                    f"Column '{col}' is entirely missing.",
                    col,
                )
            )
            continue
        if cur_missing - ref_missing > max_missing_increase:
            issues.append(
                QualityIssue(
                    "missing_rate_increase",
                    "quality_degradation",
                    "high" if cur_missing - ref_missing > 0.25 else "medium",
                    f"Missing rate of '{col}' rose from {ref_missing:.1%} to {cur_missing:.1%}.",
                    col,
                    {"reference_missing_rate": ref_missing, "current_missing_rate": cur_missing},
                )
            )
        if not spec.get("nullable", True) and cur_missing > 0:
            issues.append(
                QualityIssue(
                    "unexpected_nulls",
                    "schema",
                    "medium",
                    f"Column '{col}' contains nulls but was non-nullable.",
                    col,
                    {"missing_rate": cur_missing},
                )
            )
        if spec["type"] in ("integer", "float"):
            x = pd.to_numeric(s, errors="coerce")
            n_inf = int(np.isinf(x).sum())
            if n_inf:
                issues.append(
                    QualityIssue(
                        "infinite_values",
                        "pipeline_failure",
                        "high",
                        f"Column '{col}' has {n_inf} infinite values.",
                        col,
                        {"count": n_inf},
                    )
                )
            finite = x.replace([np.inf, -np.inf], np.nan).dropna()
            if "min" in spec and len(finite):
                below = int((finite < spec["min"]).sum())
                above = int((finite > spec["max"]).sum())
                if below or above:
                    issues.append(
                        QualityIssue(
                            "out_of_range",
                            "quality_degradation",
                            "low",
                            f"Column '{col}' has {below + above} values outside the reference "
                            f"range [{spec['min']:.4g}, {spec['max']:.4g}].",
                            col,
                            {"below": below, "above": above},
                        )
                    )
            if col in reference.columns and len(finite):
                ref_f = (
                    pd.to_numeric(reference[col], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )
                if len(ref_f) and ref_f.nunique() > 1:
                    rate, lo, hi = _iqr_outlier_rate(ref_f, finite)
                    if rate > max_outlier_rate:
                        issues.append(
                            QualityIssue(
                                "outliers",
                                "quality_degradation",
                                "medium",
                                f"{rate:.1%} of '{col}' values are extreme outliers (3xIQR).",
                                col,
                                {"rate": rate, "lower_fence": lo, "upper_fence": hi},
                            )
                        )
            if (
                len(finite) > 1
                and finite.nunique() == 1
                and (col not in reference.columns or reference[col].nunique() > 1)
            ):
                issues.append(
                    QualityIssue(
                        "constant_feature",
                        "quality_degradation",
                        "medium",
                        f"Column '{col}' became constant.",
                        col,
                        {"value": float(finite.iloc[0])},
                    )
                )
        elif "categories" in spec:
            known = set(spec["categories"])
            vals = s.dropna().astype(str)
            invalid = vals[~vals.isin(known)]
            if len(invalid):
                issues.append(
                    QualityIssue(
                        "invalid_categories",
                        "quality_degradation",
                        "medium" if len(invalid) / max(len(vals), 1) > 0.01 else "low",
                        f"Column '{col}' has {invalid.nunique()} unseen categories "
                        f"({len(invalid)} rows).",
                        col,
                        {
                            "examples": invalid.value_counts().head(10).index.tolist(),
                            "rate": len(invalid) / max(len(vals), 1),
                        },
                    )
                )

    dup = int(current.duplicated().sum()) if not current.empty else 0
    ref_dup_rate = float(reference.duplicated().mean()) if len(reference) else 0.0
    if dup and dup / len(current) > ref_dup_rate + 0.01:
        issues.append(
            QualityIssue(
                "duplicates",
                "quality_degradation",
                "medium",
                f"{dup} duplicate rows in the current data.",
                None,
                {"count": dup, "reference_rate": ref_dup_rate},
            )
        )

    if timestamp_column and timestamp_column in current.columns and not current.empty:
        ts = pd.to_datetime(current[timestamp_column], errors="coerce", utc=True, format="mixed")
        bad = int(ts.isna().sum() - current[timestamp_column].isna().sum())
        if bad:
            issues.append(
                QualityIssue(
                    "unparseable_timestamps",
                    "pipeline_failure",
                    "high",
                    f"{bad} timestamps could not be parsed.",
                    timestamp_column,
                    {"count": bad},
                )
            )
        now = now or pd.Timestamp.now(tz="UTC")
        future = int((ts > now + pd.Timedelta(minutes=5)).sum())
        if future:
            issues.append(
                QualityIssue(
                    "future_timestamps",
                    "freshness",
                    "medium",
                    f"{future} timestamps are in the future.",
                    timestamp_column,
                    {"count": future},
                )
            )
        if ts.notna().any() and max_age_hours is not None:
            age = (now - ts.max()).total_seconds() / 3600
            if age > max_age_hours:
                issues.append(
                    QualityIssue(
                        "stale_data",
                        "freshness",
                        "high",
                        f"Newest record is {age:.1f} h old (limit {max_age_hours} h).",
                        timestamp_column,
                        {"age_hours": age},
                    )
                )
        if ts.notna().sum() > 1 and not ts.dropna().is_monotonic_increasing:
            issues.append(
                QualityIssue(
                    "non_monotonic_timestamps",
                    "freshness",
                    "info",
                    "Timestamps are not in increasing order.",
                    timestamp_column,
                )
            )

    order = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}
    issues.sort(key=lambda i: order[i.severity], reverse=True)
    by_cat: dict[str, int] = {}
    for i in issues:
        by_cat[i.category] = by_cat.get(i.category, 0) + 1
    return {
        "passed": not any(i.severity in ("high", "critical") for i in issues),
        "issue_count": len(issues),
        "issues_by_category": by_cat,
        "issues": [i.to_dict() for i in issues],
        "current_profile": profile_dataset(current) if not current.empty else None,
    }


def compare_schemas(
    reference: dict[str, dict[str, Any]], current: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    missing = sorted(set(reference) - set(current))
    unexpected = sorted(set(current) - set(reference))
    changed = []
    for c in sorted(set(reference) & set(current)):
        a, b = reference[c]["type"], current[c]["type"]
        if a != b and not ({a, b} <= {"integer", "float"}):
            changed.append({"column": c, "reference_type": a, "current_type": b})
    return {
        "compatible": not missing and not changed,
        "missing_columns": missing,
        "unexpected_columns": unexpected,
        "changed_types": changed,
    }
