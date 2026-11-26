"""Leakage-safe preprocessing for internally trained models.

Imputation and encoding are part of the scikit-learn ``Pipeline`` so they are
fitted on training rows only and re-applied unchanged at inference. Unknown
categories are ignored rather than raising, and missing values are imputed,
so stress tests that inject them exercise the model instead of crashing it.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numerical: list[str], categorical: list[str], scale: bool = True
) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)),
    ]
    transformers = []
    if numerical:
        transformers.append(("num", Pipeline(num_steps), numerical))
    if categorical:
        transformers.append(("cat", Pipeline(cat_steps), categorical))
    if not transformers:
        raise ValueError("at least one feature is required")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
