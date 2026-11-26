import numpy as np
import pandas as pd
import pytest

from ml_engine.drift.base import DetectorInputError, ResultStatus, clean_categorical, clean_numeric
from ml_engine.drift.ks_test import KSDetector


def test_clean_numeric_reports_removed_values():
    arr, removed = clean_numeric([1.0, np.nan, np.inf, -np.inf, 2.0])
    assert arr.tolist() == [1.0, 2.0]
    assert removed == {"missing_removed": 1, "infinite_removed": 2}


def test_clean_numeric_rejects_text():
    with pytest.raises(DetectorInputError):
        clean_numeric(["a", "b"])


def test_clean_categorical_drops_missing_and_stringifies():
    s, removed = clean_categorical(pd.Series(["a", None, 3]))
    assert s.tolist() == ["a", "3"]
    assert removed["missing_removed"] == 1


def test_insufficient_samples_are_not_evaluated():
    r = KSDetector().detect([1.0, 2.0], [1.0, 2.0, 3.0])
    assert r.status == ResultStatus.INSUFFICIENT_DATA
    assert r.drift_detected is False
    assert r.statistic is None and r.p_value is None


def test_empty_dataset_is_handled():
    r = KSDetector().detect([], [])
    assert r.status == ResultStatus.INSUFFICIENT_DATA
    assert r.reference_size == 0


def test_invalid_alpha_rejected():
    with pytest.raises(ValueError):
        KSDetector(threshold=1.5)


def test_result_exposes_required_fields(normal_pair):
    r = KSDetector().detect(*normal_pair, feature="x").to_dict()
    for key in (
        "detector",
        "detector_version",
        "statistic",
        "threshold",
        "p_value",
        "reference_size",
        "current_size",
        "drift_detected",
        "duration_ms",
        "interpretation",
    ):
        assert key in r
    assert r["feature"] == "x"
    assert r["duration_ms"] >= 0
