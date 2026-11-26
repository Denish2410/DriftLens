import pytest

from ml_engine.datasets.synthetic import make_churn, make_house_prices
from ml_engine.models.adapters import PipelineAdapter
from ml_engine.models.training import TrainingConfig, train_model
from ml_engine.stress_testing.runner import StressScenario, StressTestConfig, run_stress_test


@pytest.fixture(scope="module")
def setup():
    d = make_churn(3000, seed=1)
    model = train_model(
        d.frame,
        TrainingConfig(
            "binary_classification",
            d.target,
            d.features,
            d.categorical,
            algorithm="logistic_regression",
        ),
    )
    return d, PipelineAdapter(model), model.test_frame


def _cfg(d, scenarios, **kw):
    base = {
        "severities": [0.0, 0.5, 1.0],
        "metric": "roc_auc",
        "min_acceptable": 0.7,
        "trials": 2,
        "seed": 3,
        "target": d.target,
    }
    return StressTestConfig(scenarios=scenarios, **{**base, **kw})


def test_noise_sweep_degrades_and_is_measured(setup):
    d, adapter, test = setup
    res = run_stress_test(
        adapter, test, _cfg(d, [StressScenario("gaussian_noise", ["tenure_months"])])
    )
    aggs = {a["severity"]: a for a in res["aggregates"]}
    assert res["baseline"]["value"] == pytest.approx(aggs[0.0]["metric_mean"])
    assert aggs[1.0]["metric_mean"] < aggs[0.0]["metric_mean"]
    assert aggs[1.0]["absolute_loss"] > 0
    assert aggs[0.5]["ci95_low"] is not None
    assert res["completed_trials"] == res["planned_trials"] == 6


def test_requires_oracle_without_oracle_reports_unavailable(setup):
    d, adapter, test = setup
    res = run_stress_test(adapter, test, _cfg(d, [StressScenario("mean_shift", ["usage_hours"])]))
    shifted = [t for t in res["trials"] if t["severity"] > 0]
    assert all(t["labels_source"] == "unavailable" and t["metric_value"] is None for t in shifted)
    assert all(t["prediction_shift"] is not None for t in shifted)  # outputs still analysed


def test_requires_oracle_with_oracle_relabels(setup):
    d, adapter, test = setup
    res = run_stress_test(
        adapter, test, _cfg(d, [StressScenario("mean_shift", ["usage_hours"])]), oracle=d.oracle
    )
    shifted = [t for t in res["trials"] if t["severity"] > 0]
    assert all(t["labels_source"] == "oracle" and t["metric_value"] is not None for t in shifted)


def test_results_are_reproducible(setup):
    d, adapter, test = setup
    cfg = _cfg(d, [StressScenario("missing_injection", ["tenure_months", "contract"])])
    a, b = run_stress_test(adapter, test, cfg), run_stress_test(adapter, test, cfg)
    assert [t["metric_value"] for t in a["trials"]] == [t["metric_value"] for t in b["trials"]]


def test_progress_and_cancellation(setup):
    d, adapter, test = setup
    calls = []
    res = run_stress_test(
        adapter,
        test,
        _cfg(d, [StressScenario("gaussian_noise", ["usage_hours"])]),
        progress=lambda done, total: calls.append(done),
        should_cancel=lambda: len(calls) >= 2,
    )
    assert res["cancelled"] is True
    assert res["completed_trials"] == 2 < res["planned_trials"]


def test_errors_are_recorded_not_hidden(setup):
    d, adapter, test = setup
    res = run_stress_test(
        adapter,
        test,
        _cfg(
            d,
            [StressScenario("category_frequency_shift", ["contract"], {"target_category": "nope"})],
        ),
    )
    assert all(t["error"] and t["metric_value"] is None for t in res["trials"])
    assert all(a["metric_mean"] is None and a["failed_trials"] == 2 for a in res["aggregates"])


def test_regression_stress():
    d = make_house_prices(1500, seed=0)
    m = train_model(
        d.frame,
        TrainingConfig("regression", d.target, d.features, d.categorical, algorithm="ridge"),
    )
    res = run_stress_test(
        PipelineAdapter(m),
        m.test_frame,
        StressTestConfig(
            [StressScenario("scaling_change", ["area_sqft"])],
            [0.0, 0.2],
            "rmse",
            60000,
            trials=1,
            target=d.target,
        ),
    )
    a0, a1 = res["aggregates"]
    assert a1["metric_mean"] > a0["metric_mean"]  # rmse grows
    assert a1["absolute_loss"] > 0  # loss oriented for lower-is-better metric


def test_config_validation(setup):
    d, _, _ = setup
    for bad in ({"severities": [1.5]}, {"trials": 0}, {"metric": "vibes"}):
        with pytest.raises(ValueError):
            _cfg(d, [StressScenario("gaussian_noise", ["usage_hours"])], **bad).validate()
