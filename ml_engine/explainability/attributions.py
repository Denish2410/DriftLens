"""Feature attributions for trusted pipeline models.

* Permutation importance in the original feature space (model-agnostic).
* SHAP values computed with SHAP's permutation explainer on the transformed
  feature matrix, then summed back to original features (one-hot columns of a
  categorical feature add up, preserving additivity).
* Reference vs current attribution comparison (mean |SHAP| per feature).

Explanations are computed on deterministic samples whose sizes are reported,
because exact SHAP is expensive.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from ml_engine.models.adapters import PipelineAdapter


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)


def permutation_feature_importance(
    adapter: PipelineAdapter,
    frame: pd.DataFrame,
    target: str,
    n_repeats: int = 5,
    seed: int = 0,
    max_rows: int = 2000,
) -> dict[str, Any]:
    data = _sample(frame[frame[target].notna()], max_rows, seed)
    y = data[target].to_numpy()
    if adapter.classes is not None:
        y = np.array([adapter.classes.index(v) for v in y])
        scoring = "roc_auc" if len(adapter.classes) == 2 else "accuracy"
    else:
        scoring = "neg_root_mean_squared_error"
    res = permutation_importance(
        adapter.pipeline,
        data[adapter.features],
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    rows = sorted(
        (
            {"feature": f, "importance_mean": float(m), "importance_std": float(s)}
            for f, m, s in zip(
                adapter.features, res.importances_mean, res.importances_std, strict=True
            )
        ),
        key=lambda r: r["importance_mean"],
        reverse=True,
    )
    return {
        "method": "permutation",
        "scoring": scoring,
        "sample_size": len(data),
        "n_repeats": n_repeats,
        "features": rows,
    }


def _feature_groups(adapter: PipelineAdapter) -> list[list[int]]:
    pre = adapter.pipeline.named_steps["preprocess"]
    names = list(pre.get_feature_names_out())
    groups = []
    for f in adapter.features:
        idx = [i for i, n in enumerate(names) if n == f or n.startswith(f"{f}_")]
        groups.append(idx)
    return groups


def shap_values(
    adapter: PipelineAdapter,
    frame: pd.DataFrame,
    background: pd.DataFrame,
    max_rows: int = 200,
    max_background: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    import shap

    pre = adapter.pipeline.named_steps["preprocess"]
    model = adapter.pipeline.named_steps["model"]
    x = pre.transform(_sample(frame, max_rows, seed)[adapter.features])
    bg = pre.transform(_sample(background, max_background, seed)[adapter.features])
    if adapter.classes is not None:
        pos = 1 if len(adapter.classes) == 2 else None
        if pos is None:
            raise ValueError("SHAP summaries currently support binary classifiers and regressors")

        def fn(a: np.ndarray) -> np.ndarray:
            return model.predict_proba(a)[:, pos]
    else:

        def fn(a: np.ndarray) -> np.ndarray:
            return model.predict(a)

    explainer = shap.explainers.Permutation(fn, shap.maskers.Independent(bg), seed=seed)
    exp = explainer(np.asarray(x, dtype=float), max_evals=2 * x.shape[1] + 1)
    raw = np.asarray(exp.values)
    grouped = np.column_stack(
        [raw[:, g].sum(axis=1) if g else np.zeros(len(raw)) for g in _feature_groups(adapter)]
    )
    base = np.asarray(exp.base_values, dtype=float).reshape(-1)
    return {
        "values": grouped,
        "base_values": base,
        "features": adapter.features,
        "sample_size": len(raw),
        "background_size": len(bg),
        "output": "P(positive)" if adapter.classes else "prediction",
    }


def shap_summary(sv: dict[str, Any]) -> dict[str, Any]:
    vals = sv["values"]
    mean_abs = np.abs(vals).mean(axis=0)
    order = np.argsort(-mean_abs)
    return {
        "output": sv["output"],
        "sample_size": sv["sample_size"],
        "background_size": sv["background_size"],
        "features": [
            {
                "feature": sv["features"][i],
                "mean_abs_shap": float(mean_abs[i]),
                "mean_shap": float(vals[:, i].mean()),
            }
            for i in order
        ],
    }


def local_explanation(sv: dict[str, Any], row: int) -> dict[str, Any]:
    """Waterfall data for one explained row: base value + per-feature contributions."""
    v = sv["values"][row]
    order = np.argsort(-np.abs(v))
    return {
        "base_value": float(sv["base_values"][row]),
        "prediction": float(sv["base_values"][row] + v.sum()),
        "contributions": [{"feature": sv["features"][i], "shap": float(v[i])} for i in order],
    }


def compare_attributions(
    reference: dict[str, Any], current: dict[str, Any]
) -> list[dict[str, Any]]:
    ref = {r["feature"]: r["mean_abs_shap"] for r in shap_summary(reference)["features"]}
    cur = {r["feature"]: r["mean_abs_shap"] for r in shap_summary(current)["features"]}
    rows = []
    for f in reference["features"]:
        a, b = ref.get(f, 0.0), cur.get(f, 0.0)
        rows.append(
            {
                "feature": f,
                "reference_mean_abs_shap": a,
                "current_mean_abs_shap": b,
                "change": b - a,
                "relative_change": (b - a) / a if a > 0 else None,
            }
        )
    return sorted(rows, key=lambda r: abs(r["change"]), reverse=True)
