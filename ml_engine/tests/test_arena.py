import pytest

from ml_engine.benchmarking.arena import ArenaConfig, ArenaScenario, run_arena

SCENARIOS = [
    ArenaScenario("sudden_1sd", "sudden", 1.0, length=2000, drift_start=1000),
    ArenaScenario("no_drift", "none", length=2000),
]


@pytest.fixture(scope="module")
def result():
    cfg = ArenaConfig(
        detectors=["ks_test", "psi", "page_hinkley", "adwin"],
        scenarios=SCENARIOS,
        eval_seeds=[10, 11, 12],
        window=200,
    )
    return run_arena(cfg)


def _row(res, scenario, det):
    return next(s for s in res["summary"] if s["scenario"] == scenario and s["detector"] == det)


def test_detects_known_drift_with_delay(result):
    ks = _row(result, "sudden_1sd", "ks_test")
    assert ks["detection_rate"] == 1.0 and ks["missed"] == 0
    assert 0 <= ks["mean_delay"] <= 400
    assert ks["mean_runtime_ms"] > 0 and ks["mean_peak_memory_kb"] > 0


def test_no_drift_scenario_measures_false_alarms_only(result):
    row = _row(result, "no_drift", "ks_test")
    assert row["detection_rate"] is None and row["missed"] is None
    assert 0 <= row["false_alarm_rate"] <= 1


def test_rankings_are_per_scenario(result):
    assert set(result["rankings_by_scenario"]) == {"sudden_1sd", "no_drift"}
    assert "universally" in result["note"]
    assert len(result["runs"]) == 2 * 3 * 4


def test_calibration_uses_disjoint_tuning_seeds():
    cfg = ArenaConfig(
        ["psi", "wasserstein"],
        SCENARIOS,
        eval_seeds=[1, 2],
        tuning_seeds=[100, 101],
        calibrate=True,
        target_false_alarm=0.05,
    )
    res = run_arena(cfg)
    assert set(res["calibrated_thresholds"]) == {"psi", "wasserstein"}
    assert all(t > 0 for t in res["calibrated_thresholds"].values())
    assert _row(res, "sudden_1sd", "psi")["threshold_used"] == res["calibrated_thresholds"]["psi"]


def test_validation():
    with pytest.raises(ValueError, match="disjoint"):
        ArenaConfig(["ks_test"], SCENARIOS, eval_seeds=[1], tuning_seeds=[1]).validate()
    with pytest.raises(ValueError, match="unknown"):
        ArenaConfig(["magic"], SCENARIOS, eval_seeds=[1]).validate()


def test_gradual_scenario_generation():
    x, start = ArenaScenario(
        "g", "gradual", 2.0, length=1000, drift_start=400, duration=200
    ).generate(0)
    assert start == 400 and x[:400].mean() < 0.2 and x[650:].mean() > 1.5
