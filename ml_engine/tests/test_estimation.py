import numpy as np
import pytest

from ml_engine.performance.calibration import build_calibration_profile
from ml_engine.performance.estimation import (
    ClassOrderError,
    compare_with_measured,
    estimate_accuracy,
    estimate_windows,
    positive_probability,
    validate_class_order,
)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def world(rng, n, a=2.0, b=2.0, distortion=1.0):
    """True P(y=1) ~ Beta(a, b); the model reports a distorted score.
    distortion > 1: overconfident, < 1: underconfident, 1: calibrated."""
    p_true = rng.beta(a, b, n)
    y = (rng.random(n) < p_true).astype(int)
    return _sigmoid(distortion * _logit(p_true)), y


def profile(rng, method="platt", **kw):
    s, y = world(rng, 4000, **kw)
    return build_calibration_profile(s, y, method=method, seed=0)


def check(est, scores, y, tol):
    cmp = compare_with_measured(est, scores, y, est["threshold"])
    assert est["kind"] == "estimated"
    assert abs(cmp["error"]) <= tol, cmp
    return cmp


def test_perfectly_calibrated_balanced(rng):
    prof = profile(rng, method="none")
    s, y = world(rng, 5000)
    cmp = check(estimate_accuracy(s, prof), s, y, 0.02)
    assert cmp["within_interval"]


def test_imbalanced_classes(rng):
    prof = profile(rng, a=0.5, b=8.0)
    s, y = world(rng, 8000, a=0.5, b=8.0)
    assert y.mean() < 0.1
    est = estimate_accuracy(s, prof)
    check(est, s, y, 0.02)
    assert est["predicted_positive_rate"] < 0.1


@pytest.mark.parametrize("distortion", [3.0, 0.4])
def test_over_and_underconfidence_raw_vs_calibrated(rng, distortion):
    raw_prof = profile(rng, method="none", distortion=distortion)
    fixed_prof = profile(rng, method="platt", distortion=distortion)
    s, y = world(rng, 6000, distortion=distortion)
    raw = compare_with_measured(estimate_accuracy(s, raw_prof), s, y, 0.5)
    fixed = compare_with_measured(estimate_accuracy(s, fixed_prof), s, y, 0.5)
    assert abs(raw["error"]) > 0.04  # uncalibrated confidence is not trusted blindly
    assert abs(fixed["error"]) < 0.02
    assert raw_prof["quality"] == "poor"
    if distortion > 1:
        assert raw["error"] > 0  # overconfidence overstates accuracy
    else:
        assert raw["error"] < 0  # underconfidence understates it


def test_small_and_empty_samples(rng):
    prof = profile(rng)
    s, _ = world(rng, 20)
    assert estimate_accuracy(s, prof)["kind"] == "unavailable"
    small = estimate_accuracy(world(rng, 100)[0], prof)
    assert small["kind"] == "estimated" and any("Small sample" in w for w in small["warnings"])
    width = small["sampling_interval"][1] - small["sampling_interval"][0]
    big = estimate_accuracy(world(rng, 10000)[0], prof)
    assert width > 5 * (big["sampling_interval"][1] - big["sampling_interval"][0])
    empty = estimate_accuracy([], prof)
    assert empty["kind"] == "unavailable" and empty["n"] == 0


@pytest.mark.parametrize(
    "bad,key",
    [(np.nan, "non_finite"), (np.inf, "non_finite"), (1.2, "out_of_range"), (-0.1, "out_of_range")],
)
def test_invalid_probabilities_are_unavailable_not_filtered(rng, bad, key):
    s, _ = world(rng, 500)
    s[7] = bad
    est = estimate_accuracy(s, profile(rng))
    assert est["kind"] == "unavailable" and est["value"] is None
    assert est["invalid"][key] == 1


def test_class_ordering():
    assert validate_class_order(["no", "yes"], "yes") == ("no", "yes")
    with pytest.raises(ClassOrderError):
        validate_class_order(None, 1)
    with pytest.raises(ClassOrderError):
        validate_class_order([0, 1, 2], 1)
    with pytest.raises(ClassOrderError):
        validate_class_order([0, 0], 0)
    with pytest.raises(ClassOrderError):
        validate_class_order([0, 1], "1")
    mat = np.array([[0.9, 0.1], [0.2, 0.8]])
    np.testing.assert_allclose(positive_probability(mat, ["yes", "no"], "yes"), [0.9, 0.2])
    np.testing.assert_allclose(positive_probability(mat, ["no", "yes"], "yes"), [0.1, 0.8])
    with pytest.raises(ClassOrderError):
        positive_probability(mat, None, 1)
    with pytest.raises(ClassOrderError):
        positive_probability(np.ones((2, 3)) / 3, [0, 1, 2], 1)


def test_missing_calibration_evidence(rng):
    s, _ = world(rng, 500)
    assert "no calibration evidence" in estimate_accuracy(s, None)["reason"]
    assert estimate_accuracy(s, {"status": "unavailable"})["kind"] == "unavailable"


def test_label_shift_is_flagged_and_breaks_the_estimate(rng):
    prof = profile(rng)
    s, y = world(rng, 20000)
    keep = (y == 1) | (rng.random(len(y)) < 0.25)  # positives now dominate: P(y) changed
    s, y = s[keep], y[keep]
    est = estimate_accuracy(s, prof)
    assert any("label shift" in w or "Score distribution" in w for w in est["warnings"])
    cmp = compare_with_measured(est, s, y, 0.5)
    # The bias is larger than sampling noise explains: a documented failure mode.
    assert not cmp["within_sampling_interval"]


def test_concept_drift_degrades_calibration_silently(rng):
    """Same scores, different relationship: the estimator cannot see this."""
    prof = profile(rng)
    s, _ = world(rng, 6000)
    y_new = (rng.random(len(s)) < 0.5).astype(int)  # labels no longer follow the score
    est = estimate_accuracy(s, prof)
    cmp = compare_with_measured(est, s, y_new, 0.5)
    assert cmp["error"] > 0.15 and not cmp["within_interval"]
    assert est["shift_checks"]["score_psi"] < 0.2  # nothing in the inputs revealed it


def test_threshold_changes(rng):
    prof = profile(rng)
    s, y = world(rng, 8000)
    est = estimate_accuracy(s, prof, threshold=0.7)
    assert any("differs from the validated threshold" in w for w in est["warnings"])
    check(est, s, y, 0.02)
    assert est["predicted_positive_rate"] < estimate_accuracy(s, prof)["predicted_positive_rate"]
    with pytest.raises(ValueError):
        estimate_accuracy(s, prof, threshold=0)


def test_result_documents_assumptions_and_components(rng):
    est = estimate_accuracy(world(rng, 2000)[0], profile(rng))
    assert est["kind"] == "estimated" and est["assumptions"]
    lo, hi = est["interval"]
    slo, shi = est["sampling_interval"]
    assert lo <= slo <= est["value"] <= shi <= hi
    assert hi - shi == pytest.approx(est["calibration_allowance"], abs=1e-9) or hi == 1.0
    c = est["expected_confusion"]
    assert sum(c.values()) == pytest.approx(2000)
    assert (c["tp"] + c["tn"]) / 2000 == pytest.approx(est["value"])


def test_windowed_estimates_with_partial_labels(rng):
    import pandas as pd

    prof = profile(rng)
    s, y = world(rng, 900)
    ts = pd.date_range("2026-01-01", periods=900, freq="h")
    labels = np.where(np.arange(900) < 450, y, np.nan)
    rows = estimate_windows(s, ts, prof, freq="7D", y_true=labels)
    assert len(rows) == 6
    assert rows[0]["measured_accuracy"] is not None and rows[-1]["measured_accuracy"] is None
    assert all(r["estimate"]["kind"] == "estimated" for r in rows)


def test_relative_prevalence_check_for_rare_classes(rng):
    prof = profile(rng, a=0.3, b=9.0)  # ~3% positives in reference
    s, _ = world(rng, 6000, a=0.6, b=9.0)  # expected positive rate roughly doubles
    est = estimate_accuracy(s, prof)
    assert est["shift_checks"]["prevalence_ratio"] > 1.5
    assert abs(est["shift_checks"]["prevalence_shift"]) < 0.05  # absolute check alone misses it
    assert any("label shift" in w for w in est["warnings"])
