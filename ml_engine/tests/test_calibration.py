import numpy as np
import pytest

from ml_engine.performance.calibration import (
    Calibrator,
    build_calibration_profile,
    calibration_metrics,
    fit_calibrator,
    quality_label,
    resolve_method,
)


def _logit(p):
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibrated_sample(rng, n, a=2.0, b=2.0):
    p = rng.beta(a, b, n)
    y = (rng.random(n) < p).astype(int)
    return p, y


def test_platt_is_near_identity_on_calibrated_scores(rng):
    p, y = calibrated_sample(rng, 20000)
    cal = fit_calibrator(p, y, "platt")
    assert cal.params["a"] == pytest.approx(1.0, abs=0.08)
    assert cal.params["b"] == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrators_repair_overconfident_scores(rng, method):
    p, y = calibrated_sample(rng, 6000)
    over = _sigmoid(3 * _logit(np.clip(p, 1e-4, 1 - 1e-4)))
    prof = build_calibration_profile(over, y, method=method, seed=1)
    val = prof["validation"]
    assert val["calibrated"]["ece"] < val["raw"]["ece"] / 2
    assert prof["calibrator"]["method"] == method


def test_fit_and_validation_rows_are_disjoint_and_stratified(rng):
    p, y = calibrated_sample(rng, 1000)
    prof = build_calibration_profile(p, y, seed=3, validation_fraction=0.4)
    split = prof["split"]
    assert split["fit_rows"] + split["validation_rows"] == 1000
    assert split["validation_rows"] == 400 and split["stratified"]


def test_profile_is_deterministic(rng):
    p, y = calibrated_sample(rng, 1500)
    a, b = build_calibration_profile(p, y, seed=7), build_calibration_profile(p, y, seed=7)
    assert a["calibrator"] == b["calibrator"] and a["validation"] == b["validation"]


def test_unavailable_profiles():
    rng = np.random.default_rng(0)
    p, y = calibrated_sample(rng, 100)
    assert build_calibration_profile(p, y)["status"] == "unavailable"  # too few rows
    p, y = calibrated_sample(rng, 500)
    assert build_calibration_profile(p, np.ones(500, int))["status"] == "unavailable"
    p[3] = np.nan
    assert "non-finite" in build_calibration_profile(p, y)["reason"]


def test_invalid_profile_arguments(rng):
    p, y = calibrated_sample(rng, 500)
    with pytest.raises(ValueError):
        build_calibration_profile(p, y, threshold=1.0)
    with pytest.raises(ValueError):
        build_calibration_profile(p, y * 2)
    with pytest.raises(ValueError):
        fit_calibrator(p, np.zeros(500, int))


def test_poor_calibration_is_flagged(rng):
    p, y = calibrated_sample(rng, 4000)
    wrong = np.clip(1 - p, 0, 1)  # anti-calibrated, kept raw
    prof = build_calibration_profile(wrong, y, method="none")
    assert prof["quality"] == "poor" and any("unreliable" in w for w in prof["warnings"])


def test_auto_method_and_quality_bands():
    assert resolve_method("auto", 999) == "platt" and resolve_method("auto", 1000) == "isotonic"
    assert quality_label(0.01) == "good" and quality_label(0.04) == "acceptable"
    assert quality_label(0.2) == "poor"


def test_calibrator_round_trip_and_bounds(rng):
    p, y = calibrated_sample(rng, 3000)
    for m in ("none", "platt", "isotonic"):
        cal = fit_calibrator(p, y, m)
        again = Calibrator.from_dict(cal.to_dict())
        out = again.transform(np.array([0.0, 0.3, 1.0]))
        assert np.all((out >= 0) & (out <= 1))
        np.testing.assert_allclose(out, cal.transform(np.array([0.0, 0.3, 1.0])))
    with pytest.raises(ValueError):
        Calibrator.from_dict({"method": "magic"})


def test_reliability_table_counts(rng):
    p, y = calibrated_sample(rng, 1000)
    m = calibration_metrics(p, y, bins=5)
    assert sum(r["count"] for r in m["reliability"]) == 1000
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
