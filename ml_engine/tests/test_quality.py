import numpy as np
import pandas as pd

from ml_engine.quality.checks import (
    check_quality,
    column_type,
    compare_schemas,
    infer_schema,
    profile_dataset,
)


def _ref(rng, n=500):
    return pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "plan": rng.choice(["basic", "pro"], n),
            "ts": pd.date_range("2026-01-01", periods=n, freq="min").astype(str),
        }
    )


def _checks(report):
    return {i["check"] for i in report["issues"]}


def test_column_types():
    assert column_type(pd.Series([1, 2])) == "integer"
    assert column_type(pd.Series([1.5])) == "float"
    assert column_type(pd.Series(["2026-01-01", "2026-02-01"])) == "datetime"
    assert column_type(pd.Series(["x", "y"])) == "categorical"


def test_clean_batch_passes(rng):
    ref = _ref(rng)
    rep = check_quality(
        ref, _ref(rng), timestamp_column="ts", now=pd.Timestamp("2026-01-02", tz="UTC")
    )
    assert rep["passed"]


def test_pipeline_failures_detected(rng):
    ref = _ref(rng)
    cur = ref.drop(columns=["plan"]).assign(age=["x"] * len(ref), extra=1)
    rep = check_quality(ref, cur)
    assert {"missing_column", "type_changed", "unexpected_column"} <= _checks(rep)
    assert not rep["passed"]
    assert rep["issues_by_category"]["pipeline_failure"] >= 2


def test_quality_degradation_detected(rng):
    ref = _ref(rng)
    cur = _ref(rng)
    cur.loc[:150, "age"] = np.nan
    cur.loc[200:220, "age"] = 1e6
    cur.loc[300, "age"] = np.inf
    cur.loc[400:410, "plan"] = "enterprise"
    rep = check_quality(ref, cur)
    assert {
        "missing_rate_increase",
        "outliers",
        "out_of_range",
        "infinite_values",
        "invalid_categories",
    } <= _checks(rep)


def test_constant_feature_and_duplicates(rng):
    ref = _ref(rng)
    cur = pd.concat([ref.assign(age=5.0)] * 2, ignore_index=True)
    assert {"constant_feature", "duplicates"} <= _checks(check_quality(ref, cur))


def test_freshness_checks(rng):
    ref = _ref(rng)
    cur = _ref(rng)
    cur.loc[0, "ts"] = "not a date"
    rep = check_quality(
        ref, cur, timestamp_column="ts", max_age_hours=1, now=pd.Timestamp("2026-02-01", tz="UTC")
    )
    assert {"unparseable_timestamps", "stale_data"} <= _checks(rep)


def test_empty_batch_is_critical(rng):
    rep = check_quality(_ref(rng), _ref(rng).iloc[0:0])
    assert rep["issues"][0]["check"] == "empty_batch"
    assert rep["issues"][0]["severity"] == "critical"


def test_profile_and_schema(rng):
    ref = _ref(rng)
    prof = profile_dataset(ref)
    assert prof["rows"] == 500 and prof["column_profiles"]["age"]["missing"] == 0
    schema = infer_schema(ref)
    assert schema["plan"]["categories"] == ["basic", "pro"]
    other = infer_schema(ref.assign(age=ref["age"].astype(str)).drop(columns="ts"))
    diff = compare_schemas(schema, other)
    assert not diff["compatible"]
    assert diff["missing_columns"] == ["ts"]
    assert diff["changed_types"][0]["column"] == "age"


def test_source_dataframe_not_mutated(rng):
    ref, cur = _ref(rng), _ref(rng)
    before = cur.copy()
    check_quality(ref, cur, timestamp_column="ts")
    pd.testing.assert_frame_equal(cur, before)
