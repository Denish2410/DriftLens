import numpy as np
from scipy import stats

from ml_engine.drift.ks_test import KSDetector


def test_matches_scipy_reference(shifted_pair):
    ref, cur = shifted_pair
    r = KSDetector().detect(ref, cur)
    expected = stats.ks_2samp(ref, cur)
    assert np.isclose(r.statistic, expected.statistic)
    assert np.isclose(r.p_value, expected.pvalue)


def test_detects_mean_shift(shifted_pair):
    r = KSDetector().detect(*shifted_pair)
    assert r.drift_detected
    assert r.effect_size == r.statistic


def test_no_drift_on_same_distribution(normal_pair):
    assert not KSDetector().detect(*normal_pair).drift_detected


def test_false_positive_rate_close_to_alpha():
    rng = np.random.default_rng(7)
    det = KSDetector(threshold=0.05)
    hits = sum(
        det.detect(rng.normal(size=300), rng.normal(size=300)).drift_detected for _ in range(200)
    )
    assert hits / 200 < 0.1


def test_constant_columns_identical_no_drift():
    r = KSDetector().detect(np.ones(100), np.ones(100))
    assert r.statistic == 0.0
    assert not r.drift_detected


def test_unequal_sample_sizes(rng):
    r = KSDetector().detect(rng.normal(size=5000), rng.normal(size=60))
    assert r.reference_size == 5000 and r.current_size == 60


def test_missing_values_removed_and_reported(rng):
    ref = rng.normal(size=100)
    cur = np.r_[rng.normal(size=100), [np.nan] * 5]
    r = KSDetector().detect(ref, cur)
    assert r.current_size == 100
    assert r.details["current_removed"]["missing_removed"] == 5
