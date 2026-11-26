import pytest

from ml_engine.stress_testing.failure_boundary import estimate_boundary


def test_spec_example_boundary_between_30_and_40():
    sev = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    f1 = [0.96, 0.95, 0.92, 0.87, 0.79, 0.68]
    b = estimate_boundary(sev, f1, 0.80, "f1")
    assert b["status"] == "boundary_found"
    assert b["boundary_interval"] == [0.3, 0.4]
    assert b["crossings"][0]["interpolated_severity"] == pytest.approx(0.3875)
    assert not b["non_monotonic"] and not b["multiple_crossings"]
    assert "not a guarantee" in b["caveat"]


def test_non_monotonic_with_multiple_crossings():
    b = estimate_boundary([0, 0.25, 0.5, 0.75, 1.0], [0.9, 0.7, 0.85, 0.6, 0.5], 0.8, "f1")
    assert b["non_monotonic"] and b["multiple_crossings"]
    assert [c["direction"] for c in b["crossings"]] == ["fails", "recovers", "fails"]
    assert b["boundary_interval"] == [0.0, 0.25]


def test_lower_is_better_metric():
    b = estimate_boundary([0, 0.5, 1.0], [10.0, 20.0, 40.0], 25.0, "rmse")
    assert b["boundary_interval"] == [0.5, 1.0]


def test_no_failure_and_baseline_failure():
    assert estimate_boundary([0, 1], [0.9, 0.85], 0.8, "f1")["status"] == "no_failure_observed"
    assert estimate_boundary([0, 1], [0.7, 0.6], 0.8, "f1")["status"] == "fails_at_baseline"


def test_missing_points_are_reported_not_filled():
    b = estimate_boundary([0, 0.5, 1.0], [0.9, None, 0.7], 0.8, "f1")
    assert b["missing_severities"] == [0.5]
    assert b["boundary_interval"] == [0.0, 1.0]
    assert estimate_boundary([0, 1], [None, None], 0.8, "f1")["status"] == "unavailable"


def test_conservative_interval_uses_pessimistic_bound():
    b = estimate_boundary(
        [0, 0.2, 0.4], [0.9, 0.85, 0.75], 0.8, "f1", pessimistic_values=[0.88, 0.78, 0.7]
    )
    assert b["boundary_interval"] == [0.2, 0.4]
    assert b["conservative_interval"] == [0.0, 0.2]
