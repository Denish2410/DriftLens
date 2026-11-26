from ml_engine.recommendations.engine import Evidence, recommend


def _types(recs):
    return [r["type"] for r in recs]


DEGRADED = [{"metric": "f1", "degraded": True, "relative_degradation": 0.2, "current": 0.6}]


def test_no_evidence_means_continue_monitoring():
    recs = recommend(Evidence())
    assert _types(recs) == ["continue_monitoring"]
    assert recs[0]["severity"] == "info"


def test_prediction_drift_alone_never_triggers_retraining():
    recs = recommend(Evidence(prediction_drift=True))
    assert "retrain_with_representative_data" not in _types(recs)
    assert "continue_monitoring" in _types(recs)


def test_retrain_requires_degradation_and_important_drift():
    recs = recommend(
        Evidence(
            drifted_features=["tenure"],
            important_features=["tenure"],
            performance_findings=DEGRADED,
        )
    )
    assert recs[0]["type"] == "retrain_with_representative_data"
    r = recs[0]
    for key in (
        "evidence",
        "assumptions",
        "limitations",
        "related_metrics",
        "affected_features",
        "suggested_action",
        "expected_benefit",
    ):
        assert r[key]
    assert r["affected_features"] == ["tenure"]


def test_degradation_without_drift_recommends_investigation():
    assert (
        _types(recommend(Evidence(performance_findings=DEGRADED)))[0] == "investigate_performance"
    )


def test_drift_without_labels_recommends_label_collection():
    recs = recommend(Evidence(drifted_features=["a"], labels_available=False))
    assert "collect_labels" in _types(recs)


def test_pipeline_failure_is_critical_and_first():
    recs = recommend(
        Evidence(
            drifted_features=["a"],
            important_features=["a"],
            performance_findings=DEGRADED,
            quality_issues=[
                {
                    "category": "pipeline_failure",
                    "severity": "critical",
                    "check": "missing_column",
                    "message": "Column 'a' missing",
                    "column": "a",
                }
            ],
        )
    )
    assert recs[0]["type"] == "fix_data_pipeline" and recs[0]["severity"] == "critical"


def test_other_rules():
    recs = recommend(
        Evidence(
            calibration_change=0.05,
            subgroup_degradation=[{"group": "x", "metric": "f1", "value": 0.4, "overall": 0.8}],
            stress_boundaries={
                "noise": {"status": "boundary_found", "boundary_interval": [0.2, 0.3]}
            },
            previous_version_better={"f1": [0.7, 0.8]},
            quality_issues=[
                {
                    "category": "quality_degradation",
                    "severity": "medium",
                    "check": "missing_rate_increase",
                    "message": "m",
                    "column": "a",
                }
            ],
        )
    )
    assert {
        "evaluate_calibration",
        "investigate_subgroup",
        "review_robustness",
        "rollback_model_version",
        "improve_missing_value_handling",
    } <= set(_types(recs))
