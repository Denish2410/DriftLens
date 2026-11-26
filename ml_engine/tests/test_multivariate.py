import numpy as np
import pandas as pd
import pytest

from ml_engine.drift.base import ResultStatus
from ml_engine.drift.multivariate import (
    ClassifierTwoSampleDetector,
    MMDDetector,
    PCAReconstructionDetector,
)


def _correlated(rng, rho, n=1500):
    cov = [[1, rho], [rho, 1]]
    return pd.DataFrame(rng.multivariate_normal([0, 0], cov, n), columns=["a", "b"])


def test_pca_detects_correlation_change_invisible_to_marginals(rng):
    ref, cur = _correlated(rng, 0.95), _correlated(rng, -0.95)
    r = PCAReconstructionDetector().detect(ref, cur)
    assert r.drift_detected
    assert r.effect_size > 1.0  # error grows strongly


def test_pca_no_drift(rng):
    r = PCAReconstructionDetector().detect(_correlated(rng, 0.9), _correlated(rng, 0.9))
    assert not r.drift_detected


def test_pca_needs_two_columns(rng):
    r = PCAReconstructionDetector().detect(
        pd.DataFrame({"a": rng.normal(size=100)}), pd.DataFrame({"a": rng.normal(size=100)})
    )
    assert r.status == ResultStatus.NOT_APPLICABLE


def test_mmd_detects_shift_and_is_deterministic(rng):
    ref = pd.DataFrame(rng.normal(0, 1, (300, 3)))
    cur = pd.DataFrame(rng.normal(0.4, 1, (300, 3)))
    a = MMDDetector(n_permutations=100, random_state=1).detect(ref, cur)
    b = MMDDetector(n_permutations=100, random_state=1).detect(ref, cur)
    assert a.drift_detected
    assert a.statistic == b.statistic and a.p_value == b.p_value
    assert 0 < a.p_value <= 1


def test_mmd_no_drift(rng):
    ref = pd.DataFrame(rng.normal(0, 1, (200, 2)))
    cur = pd.DataFrame(rng.normal(0, 1, (200, 2)))
    assert not MMDDetector(n_permutations=100).detect(ref, cur).drift_detected


def test_classifier_two_sample_with_categoricals(rng):
    n = 600
    ref = pd.DataFrame({"x": rng.normal(0, 1, n), "c": rng.choice(["u", "v"], n)})
    cur = pd.DataFrame({"x": rng.normal(1.0, 1, n), "c": rng.choice(["u", "v"], n)})
    r = ClassifierTwoSampleDetector().detect(ref, cur)
    assert r.drift_detected and r.statistic > 0.6
    assert r.details["most_discriminative_features"][0]["feature"] == "x"


def test_classifier_two_sample_no_drift(rng):
    ref = pd.DataFrame({"x": rng.normal(size=500), "y": rng.normal(size=500)})
    cur = pd.DataFrame({"x": rng.normal(size=500), "y": rng.normal(size=500)})
    r = ClassifierTwoSampleDetector().detect(ref, cur)
    assert r.statistic < 0.58


def test_rows_with_missing_values_removed(rng):
    ref = pd.DataFrame(rng.normal(size=(100, 2)), columns=["a", "b"])
    cur = ref.copy()
    cur.iloc[:10, 0] = np.nan
    r = MMDDetector(n_permutations=50).detect(ref, cur)
    assert r.details["current_removed"]["rows_with_missing_removed"] == 10


def test_invalid_auc_threshold():
    with pytest.raises(ValueError):
        ClassifierTwoSampleDetector(threshold=0.3)
