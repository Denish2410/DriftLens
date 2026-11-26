import pandas as pd

from ml_engine.drift.analysis import DriftAnalysisConfig, analyze_drift, infer_kind
from ml_engine.drift.base import DataKind
from ml_engine.drift.registry import DETECTORS, describe_all, get_detector


def test_infer_kind():
    assert infer_kind(pd.Series([1.0, 2.0])) == DataKind.NUMERICAL
    assert infer_kind(pd.Series(["a", "b"])) == DataKind.CATEGORICAL
    assert infer_kind(pd.Series([True, False])) == DataKind.CATEGORICAL
    assert infer_kind(pd.Series([0, 1, 0, 1]), max_categories_numeric=5) == DataKind.CATEGORICAL


def test_analysis_flags_shifted_features_only(mixed_frames):
    ref, cur = mixed_frames
    report = analyze_drift(ref, cur)
    assert set(report.drifted_features) == {"income", "plan"}
    assert report.multivariate  # two numeric columns -> PCA check runs
    body = report.to_dict()
    assert body["summary"]["features_evaluated"] == 3


def test_p_values_are_corrected(mixed_frames):
    ref, cur = mixed_frames
    report = analyze_drift(ref, cur, config=DriftAnalysisConfig(correction="bonferroni"))
    ks = [r for f in report.features for r in f.results if r.detector == "ks_test"]
    for r in ks:
        assert r.details["correction"] == "bonferroni"
        assert r.p_value >= r.details["raw_p_value"]


def test_missing_feature_is_skipped(mixed_frames):
    ref, cur = mixed_frames
    report = analyze_drift(ref, cur, features=["age", "nope"])
    assert "nope" in report.skipped_features


def test_custom_thresholds_applied(mixed_frames):
    ref, cur = mixed_frames
    cfg = DriftAnalysisConfig(
        numerical_detectors=("psi",), thresholds={"psi": 5.0}, multivariate_detectors=()
    )
    report = analyze_drift(ref, cur, features=["income"], config=cfg)
    assert report.features[0].results[0].threshold == 5.0
    assert not report.features[0].drift_detected


def test_registry_is_complete():
    assert len(DETECTORS) == 12
    assert get_detector("ks_test").name == "ks_test"
    assert {d["name"] for d in describe_all()} == set(DETECTORS)
