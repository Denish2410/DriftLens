import numpy as np
import pytest

from ml_engine.drift.streaming import ADWINDetector, DDMDetector, PageHinkleyDetector


def _step_stream(rng, before=1000, after=1000, shift=2.0):
    return np.r_[rng.normal(0, 1, before), rng.normal(shift, 1, after)]


def test_adwin_detects_step_change_after_change_point(rng):
    res = ADWINDetector().run(_step_stream(rng))
    assert res.drift_detected
    assert 1000 <= res.detections[0] < 1200


def test_adwin_quiet_on_stationary_stream(rng):
    assert len(ADWINDetector().run(rng.normal(0, 1, 2000)).detections) <= 1


def test_page_hinkley_detects_increase(rng):
    res = PageHinkleyDetector(threshold=25).run(_step_stream(rng))
    assert res.drift_detected
    assert res.detections[0] >= 1000
    assert res.detections[0] - 1000 < 100


def test_page_hinkley_quiet_on_stationary(rng):
    assert not PageHinkleyDetector(threshold=50).run(rng.normal(0, 1, 2000)).drift_detected


def test_ddm_detects_error_rate_increase(rng):
    errors = np.r_[rng.random(1500) < 0.1, rng.random(1500) < 0.4].astype(float)
    res = DDMDetector().run(errors)
    assert res.drift_detected
    assert res.detections[0] >= 1500


def test_ddm_requires_binary_stream():
    with pytest.raises(ValueError):
        DDMDetector().run([0.5, 1.0])


def test_stream_rejects_non_finite():
    with pytest.raises(ValueError):
        PageHinkleyDetector().update(float("nan"))


def test_run_is_repeatable(rng):
    stream = _step_stream(rng)
    det = PageHinkleyDetector(threshold=25)
    assert det.run(stream).detections == det.run(stream).detections


def test_parameter_validation():
    with pytest.raises(ValueError):
        ADWINDetector(delta=2)
    with pytest.raises(ValueError):
        DDMDetector(warning_level=3, drift_level=2)
