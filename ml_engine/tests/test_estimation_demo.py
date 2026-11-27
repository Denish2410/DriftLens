"""Estimated vs measured accuracy on the demo datasets (real training and inference)."""

import pytest

from ml_engine.performance.estimation_validation import SCENARIOS, run_validation


@pytest.fixture(scope="module")
def rows():
    return {
        (r["dataset"], r["scenario"]): r
        for r in run_validation(seed=0, algorithms=("logistic_regression",), train_rows=6000)
    }


def test_all_scenarios_ran(rows):
    assert len(rows) == 2 * len(SCENARIOS)
    assert all(r["estimated"] is not None and r["measured"] is not None for r in rows.values())


@pytest.mark.parametrize("dataset", ["customer_churn", "fraud_detection"])
def test_estimate_tracks_measured_accuracy_without_shift(rows, dataset):
    r = rows[(dataset, "same_distribution")]
    assert abs(r["error"]) < 0.03
    assert r["within_interval"]


def test_prevalence_shift_breaks_the_estimate(rows):
    r = rows[("customer_churn", "prevalence_shift")]
    assert r["error"] > 0.05 and not r["within_interval"]


def test_concept_drift_is_invisible_without_labels(rows):
    r = rows[("customer_churn", "concept_drift")]
    assert r["error"] > 0.04 and not r["within_interval"]
