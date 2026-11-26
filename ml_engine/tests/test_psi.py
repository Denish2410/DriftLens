import numpy as np
import pytest

from ml_engine.drift.psi import PSIDetector, population_stability_index


def test_identical_samples_have_zero_psi(rng):
    x = rng.normal(size=1000)
    psi, *_ = population_stability_index(x, x)
    assert psi == pytest.approx(0.0, abs=1e-9)


def test_hand_computed_value():
    # Reference quartiles split [0..3] into 4 equal bins; current puts 70% in first bin.
    ref = np.repeat([0.5, 1.5, 2.5, 3.5], 25)
    cur = np.r_[np.repeat(0.5, 70), np.repeat(1.5, 10), np.repeat(2.5, 10), np.repeat(3.5, 10)]
    psi, _edges, p, q = population_stability_index(ref, cur, bins=4)
    expected = sum((qi - pi) * np.log(qi / pi) for pi, qi in zip(p, q, strict=True))
    assert psi == pytest.approx(expected)
    assert psi > 0.2


def test_detects_shift_and_reports_band(shifted_pair):
    r = PSIDetector().detect(*shifted_pair)
    assert r.p_value is None  # distance metric: no invented p-value
    assert r.drift_detected
    assert r.details["band"] == "significant shift"


def test_stable_under_no_drift(normal_pair):
    r = PSIDetector().detect(*normal_pair)
    assert r.statistic < 0.1
    assert not r.drift_detected


def test_constant_reference_is_finite():
    r = PSIDetector().detect(np.zeros(200), np.r_[np.zeros(100), np.ones(100)])
    assert np.isfinite(r.statistic)
    assert r.drift_detected


def test_rejects_too_few_bins():
    with pytest.raises(ValueError):
        PSIDetector(bins=1)
