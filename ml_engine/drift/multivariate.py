"""Multivariate drift detectors operating on whole feature tables.

* PCA reconstruction error: fit PCA on half of the reference, compare the
  per-row reconstruction errors of the held-out reference half and the current
  data with a one-sided Mann-Whitney U test. Catches changes in correlation
  structure that univariate tests miss.
* Maximum Mean Discrepancy (RBF kernel, median-heuristic bandwidth) with a
  seeded permutation test.
* Classifier two-sample test: a classifier tries to tell reference rows from
  current rows. Cross-validated ROC-AUC near 0.5 means indistinguishable.

Expensive detectors subsample deterministically and report the sizes used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from ml_engine.drift.base import (
    BaseDetector,
    DataKind,
    DecisionBasis,
    DetectorInfo,
    DetectorInputError,
)


def _as_frame(values: Any) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        return values.reset_index(drop=True)
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise DetectorInputError("multivariate detectors expect a 2-D table")
    return pd.DataFrame(arr, columns=[f"x{i}" for i in range(arr.shape[1])])


def _subsample(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= n:
        return x
    return x[rng.choice(len(x), size=n, replace=False)]


class MultivariateDetector(BaseDetector):
    """Numerical columns shared by both tables; rows with missing values dropped."""

    def __init__(
        self, threshold: float | None = None, min_samples: int | None = None, random_state: int = 0
    ) -> None:
        super().__init__(threshold, min_samples)
        self.random_state = random_state

    def _prepare(self, values: Any) -> tuple[pd.DataFrame, dict[str, int]]:
        frame = _as_frame(values)
        numeric = frame.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
        complete = numeric.dropna()
        return complete, {"rows_with_missing_removed": int(len(numeric) - len(complete))}

    @staticmethod
    def _aligned(
        reference: pd.DataFrame, current: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        cols = [c for c in reference.columns if c in set(current.columns)]
        if not cols:
            raise DetectorInputError("reference and current share no numerical columns")
        return reference[cols].to_numpy(float), current[cols].to_numpy(float), cols


class PCAReconstructionDetector(MultivariateDetector):
    info = DetectorInfo(
        name="pca_reconstruction",
        version="1.0.0",
        data_kind=DataKind.MULTIVARIATE,
        decision_basis=DecisionBasis.P_VALUE,
        default_threshold=0.05,
        min_samples=50,
        description="PCA reconstruction error of current vs held-out reference rows.",
        input_requirements=">=2 shared numerical columns; >=50 complete rows per table.",
    )

    def __init__(
        self,
        threshold: float | None = None,
        min_samples: int | None = None,
        random_state: int = 0,
        explained_variance: float = 0.9,
    ) -> None:
        super().__init__(threshold, min_samples, random_state)
        if not 0 < explained_variance < 1:
            raise ValueError("explained_variance must be in (0, 1)")
        self.explained_variance = explained_variance

    def _compute(
        self, reference: pd.DataFrame, current: pd.DataFrame
    ) -> tuple[float, float | None, dict[str, Any]]:
        ref, cur, cols = self._aligned(reference, current)
        if len(cols) < 2:
            return (
                0.0,
                None,
                {
                    "not_applicable": True,
                    "reason": "PCA reconstruction needs at least two numerical columns.",
                },
            )
        rng = np.random.default_rng(self.random_state)
        idx = rng.permutation(len(ref))
        fit_idx, hold_idx = idx[: len(ref) // 2], idx[len(ref) // 2 :]
        scaler = StandardScaler().fit(ref[fit_idx])
        scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        z_fit = (ref[fit_idx] - scaler.mean_) / scale
        pca = PCA(
            n_components=self.explained_variance, svd_solver="full", random_state=self.random_state
        ).fit(z_fit)

        def errors(x: np.ndarray) -> np.ndarray:
            z = (x - scaler.mean_) / scale
            recon = pca.inverse_transform(pca.transform(z))
            return np.mean((z - recon) ** 2, axis=1)

        e_ref, e_cur = errors(ref[hold_idx]), errors(cur)
        test = stats.mannwhitneyu(e_cur, e_ref, alternative="greater")
        base = float(np.mean(e_ref))
        rel = float(np.mean(e_cur) / base - 1.0) if base > 0 else float("inf")
        return (
            float(np.mean(e_cur)),
            float(test.pvalue),
            {
                "columns": cols,
                "n_components": int(pca.n_components_),
                "reference_holdout_error": base,
                "current_error": float(np.mean(e_cur)),
                "effect_size": rel,
                "effect_size_name": "relative_error_increase",
                "reference_holdout_size": len(hold_idx),
            },
        )


def _rbf_mmd2_unbiased(kxx: np.ndarray, kyy: np.ndarray, kxy: np.ndarray) -> float:
    m, n = kxx.shape[0], kyy.shape[0]
    sxx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
    return float(sxx + syy - 2.0 * kxy.mean())


class MMDDetector(MultivariateDetector):
    info = DetectorInfo(
        name="mmd",
        version="1.0.0",
        data_kind=DataKind.MULTIVARIATE,
        decision_basis=DecisionBasis.P_VALUE,
        default_threshold=0.05,
        min_samples=20,
        description="Unbiased RBF-kernel MMD^2 with a permutation test.",
        input_requirements=">=1 shared numerical column; >=20 complete rows per table.",
    )

    def __init__(
        self,
        threshold: float | None = None,
        min_samples: int | None = None,
        random_state: int = 0,
        n_permutations: int = 200,
        max_samples: int = 500,
    ) -> None:
        super().__init__(threshold, min_samples, random_state)
        if n_permutations < 20:
            raise ValueError("n_permutations must be >= 20")
        self.n_permutations = n_permutations
        self.max_samples = max_samples

    def _compute(
        self, reference: pd.DataFrame, current: pd.DataFrame
    ) -> tuple[float, float, dict[str, Any]]:
        ref, cur, cols = self._aligned(reference, current)
        rng = np.random.default_rng(self.random_state)
        x, y = _subsample(ref, self.max_samples, rng), _subsample(cur, self.max_samples, rng)
        scaler = StandardScaler().fit(x)
        scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        z = np.vstack([(x - scaler.mean_) / scale, (y - scaler.mean_) / scale])
        sq = np.sum(z**2, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * z @ z.T, 0.0)
        off_diag = d2[np.triu_indices_from(d2, k=1)]
        median = float(np.median(off_diag[off_diag > 0])) if np.any(off_diag > 0) else 1.0
        k = np.exp(-d2 / median)
        m = len(x)

        def stat(perm: np.ndarray) -> float:
            a, b = perm[:m], perm[m:]
            return _rbf_mmd2_unbiased(k[np.ix_(a, a)], k[np.ix_(b, b)], k[np.ix_(a, b)])

        observed = stat(np.arange(len(z)))
        exceed = sum(stat(rng.permutation(len(z))) >= observed for _ in range(self.n_permutations))
        p_value = (exceed + 1) / (self.n_permutations + 1)
        return (
            observed,
            float(p_value),
            {
                "columns": cols,
                "bandwidth_median_sq_distance": median,
                "n_permutations": self.n_permutations,
                "reference_used": int(m),
                "current_used": len(y),
                "effect_size": max(observed, 0.0),
                "effect_size_name": "mmd_squared",
            },
        )


class ClassifierTwoSampleDetector(BaseDetector):
    info = DetectorInfo(
        name="classifier_two_sample",
        version="1.0.0",
        data_kind=DataKind.MULTIVARIATE,
        decision_basis=DecisionBasis.SCORE,
        default_threshold=0.55,
        min_samples=50,
        description="Cross-validated ROC-AUC of a domain classifier (reference vs current).",
        input_requirements="Tables with shared columns; categoricals one-hot; >=50 rows each.",
    )

    def __init__(
        self,
        threshold: float | None = None,
        min_samples: int | None = None,
        random_state: int = 0,
        max_samples: int = 5000,
        folds: int = 5,
    ) -> None:
        super().__init__(threshold, min_samples)
        if not 0.5 <= self.threshold < 1:
            raise ValueError("AUC threshold must be in [0.5, 1)")
        self.random_state, self.max_samples, self.folds = random_state, max_samples, folds

    def _prepare(self, values: Any) -> tuple[pd.DataFrame, dict[str, int]]:
        return _as_frame(values), {}

    def _compute(
        self, reference: pd.DataFrame, current: pd.DataFrame
    ) -> tuple[float, None, dict[str, Any]]:
        cols = [c for c in reference.columns if c in set(current.columns)]
        if not cols:
            raise DetectorInputError("reference and current share no columns")
        rng = np.random.default_rng(self.random_state)
        ref = reference[cols].iloc[_subsample(np.arange(len(reference)), self.max_samples, rng)]
        cur = current[cols].iloc[_subsample(np.arange(len(current)), self.max_samples, rng)]
        both = pd.concat([ref, cur], ignore_index=True)
        cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(both[c])]
        if cat_cols:
            both[cat_cols] = both[cat_cols].astype(str)
            both = pd.get_dummies(both, columns=cat_cols, dtype=float)
        x = both.to_numpy(float)
        y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
        clf = HistGradientBoostingClassifier(max_iter=100, random_state=self.random_state)
        cv = StratifiedKFold(n_splits=self.folds, shuffle=True, random_state=self.random_state)
        proba = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, proba))
        clf.fit(x, y)
        importances = _shuffle_importance(clf, both.columns.tolist(), x, y, rng)
        return (
            auc,
            None,
            {
                "folds": self.folds,
                "reference_used": len(ref),
                "current_used": len(cur),
                "effect_size": max(0.0, 2 * auc - 1),
                "effect_size_name": "gini_2auc_minus_1",
                "most_discriminative_features": importances[:10],
            },
        )


def _shuffle_importance(
    clf: Any, names: list[str], x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> list[dict[str, float]]:
    """Drop in training AUC when each column is shuffled (cheap, in-sample ranking only)."""
    base = roc_auc_score(y, clf.predict_proba(x)[:, 1])
    scores = []
    for j, name in enumerate(names):
        xp = x.copy()
        xp[:, j] = rng.permutation(xp[:, j])
        scores.append(
            {
                "feature": name,
                "auc_drop": float(base - roc_auc_score(y, clf.predict_proba(xp)[:, 1])),
            }
        )
    return sorted(scores, key=lambda s: s["auc_drop"], reverse=True)
