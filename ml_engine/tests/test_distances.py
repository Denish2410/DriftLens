"""Wasserstein, Jensen-Shannon and Hellinger detectors."""

import numpy as np
import pytest
from scipy import stats

from ml_engine.drift.hellinger import HellingerDetector, hellinger_distance
from ml_engine.drift.jensen_shannon import JensenShannonDetector, js_distance
from ml_engine.drift.wasserstein import WassersteinDetector


def test_wasserstein_normalised_by_reference_std(rng):
    ref = rng.normal(0, 2, 3000)
    cur = ref + 1.0  # pure translation: W1 == 1
    r = WassersteinDetector().detect(ref, cur)
    assert r.details["raw_distance"] == pytest.approx(1.0, rel=1e-9)
    assert r.statistic == pytest.approx(1.0 / np.std(ref, ddof=1))
    assert r.drift_detected and r.p_value is None


def test_wasserstein_matches_scipy(shifted_pair):
    r = WassersteinDetector().detect(*shifted_pair)
    assert r.details["raw_distance"] == pytest.approx(stats.wasserstein_distance(*shifted_pair))


def test_wasserstein_constant_reference_uses_raw_distance():
    r = WassersteinDetector().detect(np.zeros(50), np.full(50, 0.5))
    assert r.details["normalised"] is False
    assert r.statistic == pytest.approx(0.5)


def test_js_bounds_and_identity():
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.0, 0.0, 1.0])
    assert js_distance(p, p) == pytest.approx(0.0)
    assert js_distance(p, q) == pytest.approx(1.0)  # disjoint supports


def test_js_detector(shifted_pair, normal_pair):
    assert JensenShannonDetector().detect(*shifted_pair).drift_detected
    assert not JensenShannonDetector().detect(*normal_pair).drift_detected


def test_hellinger_known_values():
    p = np.array([1.0, 0.0])
    q = np.array([0.0, 1.0])
    assert hellinger_distance(p, p) == pytest.approx(0.0)
    assert hellinger_distance(p, q) == pytest.approx(1.0)
    a, b = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    assert hellinger_distance(a, b) == pytest.approx(np.sqrt(1 - (np.sqrt(0.45) + np.sqrt(0.05))))


def test_hellinger_detector(shifted_pair, normal_pair):
    assert HellingerDetector().detect(*shifted_pair).drift_detected
    assert not HellingerDetector().detect(*normal_pair).drift_detected


@pytest.mark.parametrize("cls", [WassersteinDetector, JensenShannonDetector, HellingerDetector])
def test_distance_detectors_never_report_p_values(cls, shifted_pair):
    assert cls().detect(*shifted_pair).p_value is None
