import numpy as np
import pandas as pd
import pytest

from ml_engine.datasets.synthetic import DEMOS, make_churn, make_fraud, make_house_prices
from ml_engine.simulation.concept import generate_concept_stream
from ml_engine.simulation.patterns import make_schedule
from ml_engine.simulation.perturbations import PERTURBATIONS, apply_perturbation
from ml_engine.simulation.scenario import Scenario, frame_checksum, run_scenario


# ------------------------------------------------------------------ datasets
@pytest.mark.parametrize("name", list(DEMOS))
def test_demo_datasets_are_deterministic(name):
    a, b = DEMOS[name](n=500, seed=3), DEMOS[name](n=500, seed=3)
    pd.testing.assert_frame_equal(a.frame, b.frame)
    assert set(a.features) <= set(a.frame.columns)


def test_fraud_is_imbalanced_and_concepts_differ():
    old, new = make_fraud(20000, seed=1, concept=0), make_fraud(20000, seed=1, concept=1)
    assert 0.005 < old.frame["is_fraud"].mean() < 0.1
    assert not old.frame["is_fraud"].equals(new.frame["is_fraud"])


def test_oracles_reproduce_label_relationship():
    d = make_house_prices(3000, seed=0)
    pred = d.oracle(d.frame, np.random.default_rng(1))
    assert np.corrcoef(pred, d.frame["price"])[0, 1] > 0.9
    c = make_churn(3000, seed=0)
    assert 0.1 < c.frame["churned"].mean() < 0.6


# ------------------------------------------------------------------ perturbations
@pytest.fixture
def frame(rng):
    return make_churn(1000, seed=0).frame


def test_perturbations_never_mutate_input(frame, rng):
    before = frame.copy()
    for name, spec in PERTURBATIONS.items():
        feats = {
            "numerical": ["usage_hours"],
            "categorical": ["contract"],
            "any": ["usage_hours"],
            "target": [],
        }[spec.applies_to]
        kw = {"target": "churned"} if name == "class_prevalence_shift" else {}
        apply_perturbation(name, frame, feats, 0.5, np.random.default_rng(0), **kw)
    pd.testing.assert_frame_equal(frame, before)


def test_zero_severity_is_identity_for_value_perturbations(frame):
    for name in (
        "mean_shift",
        "variance_shift",
        "gaussian_noise",
        "scaling_change",
        "missing_injection",
        "outlier_injection",
    ):
        out = apply_perturbation(name, frame, ["usage_hours"], 0.0, np.random.default_rng(0))
        np.testing.assert_allclose(out["usage_hours"], frame["usage_hours"])


def test_mean_shift_magnitude(frame):
    out = apply_perturbation("mean_shift", frame, ["usage_hours"], 0.5, np.random.default_rng(0))
    shift = out["usage_hours"].mean() - frame["usage_hours"].mean()
    assert shift == pytest.approx(1.5 * frame["usage_hours"].std())


def test_missing_rate_scales_with_severity(frame):
    out = apply_perturbation(
        "missing_injection", frame, ["contract"], 1.0, np.random.default_rng(0)
    )
    assert 0.85 < out["contract"].isna().mean() < 0.95


def test_correlation_change_preserves_marginals(frame):
    out = apply_perturbation(
        "correlation_change", frame, ["usage_hours"], 1.0, np.random.default_rng(0)
    )
    assert sorted(out["usage_hours"]) == sorted(frame["usage_hours"])
    assert not out["usage_hours"].equals(frame["usage_hours"])


def test_class_prevalence_shift(frame):
    base = frame["churned"].mean()
    out = apply_perturbation(
        "class_prevalence_shift",
        frame,
        [],
        1.0,
        np.random.default_rng(0),
        target="churned",
        max_prevalence=0.6,
    )
    assert out["churned"].mean() == pytest.approx(0.6, abs=0.01)
    assert out["churned"].mean() != pytest.approx(base)


def test_category_frequency_shift(frame):
    out = apply_perturbation(
        "category_frequency_shift",
        frame,
        ["contract"],
        0.8,
        np.random.default_rng(0),
        target_category="two_year",
    )
    assert out["contract"].value_counts(normalize=True)["two_year"] > 0.8


def test_unseen_category_injection(frame):
    out = apply_perturbation(
        "unseen_category_injection", frame, ["contract"], 1.0, np.random.default_rng(0)
    )
    assert (out["contract"] == "__unseen__").mean() == pytest.approx(0.5, abs=0.05)


def test_invalid_severity_and_feature(frame):
    with pytest.raises(ValueError):
        apply_perturbation("mean_shift", frame, ["usage_hours"], 1.5, np.random.default_rng(0))
    with pytest.raises(KeyError):
        apply_perturbation("mean_shift", frame, ["nope"], 0.5, np.random.default_rng(0))


# ------------------------------------------------------------------ patterns
def test_patterns(rng):
    s = make_schedule("sudden", 100, 40, 0.8, rng)
    assert s.severity[:40].sum() == 0 and np.all(s.severity[40:] == 0.8)
    inc = make_schedule("incremental", 100, 20, 1.0, rng, duration=50)
    assert inc.severity[20] == 0 and inc.severity[70] == 1 and np.all(np.diff(inc.severity) >= 0)
    grad = make_schedule("gradual", 1000, 100, 1.0, rng, duration=500)
    assert set(np.unique(grad.severity)) <= {0.0, 1.0}
    assert grad.severity[100:200].mean() < grad.severity[500:600].mean()
    rec = make_schedule("recurring", 100, 10, 1.0, rng, duration=10, period=30)
    assert rec.change_points[:4] == [10, 20, 40, 50]
    with pytest.raises(ValueError):
        make_schedule("recurring", 100, 10, 1.0, rng, duration=10, period=5)


# ------------------------------------------------------------------ concept drift
@pytest.mark.parametrize("stream", ["sea", "hyperplane", "fraud"])
def test_concept_streams_change_p_y_given_x(stream):
    data = generate_concept_stream(stream, 6000, 3000, seed=0, label_noise=0.0)
    assert data.change_points == [3000]
    assert data.concept[:3000].sum() == 0 and data.concept[3000:].all()
    if stream == "sea":
        # Same x distribution before and after, different labelling rule.
        before, after = data.frame.iloc[:3000], data.frame.iloc[3000:]
        assert abs(before["x1"].mean() - after["x1"].mean()) < 0.3
        assert before["label"].mean() > after["label"].mean() + 0.1


def test_concept_stream_deterministic():
    a = generate_concept_stream("hyperplane", 500, 250, seed=9)
    b = generate_concept_stream("hyperplane", 500, 250, seed=9)
    pd.testing.assert_frame_equal(a.frame, b.frame)


# ------------------------------------------------------------------ scenarios
def test_scenario_is_reproducible_and_documents_provenance(frame):
    sc = Scenario(
        "noise-test",
        "gaussian_noise",
        ["usage_hours"],
        0.6,
        seed=11,
        pattern="gradual",
        start=200,
        duration=400,
    )
    a, b = run_scenario(frame, sc, "churn_v1"), run_scenario(frame, sc, "churn_v1")
    pd.testing.assert_frame_equal(a.generated, b.generated)
    m = a.metadata
    assert m["generated_dataset"]["checksum"] == b.metadata["generated_dataset"]["checksum"]
    assert m["original_dataset"]["checksum"] == frame_checksum(frame)
    assert m["ground_truth"]["drift_start"] == 200
    assert m["label_policy"] == "preserved"
    for key in ("name", "perturbation", "features", "severity", "seed", "start", "duration"):
        assert key in m["scenario"]
    assert m["before_after"][0]["feature"] == "usage_hours"


def test_scenario_rows_before_start_untouched(frame):
    sc = Scenario("shift", "mean_shift", ["usage_hours"], 1.0, seed=0, start=500)
    out = run_scenario(frame, sc).generated
    pd.testing.assert_series_equal(out["usage_hours"][:500], frame["usage_hours"][:500])
    assert out.attrs == {}


def test_requires_oracle_policy_is_reported(frame):
    res = run_scenario(frame, Scenario("s", "mean_shift", ["usage_hours"], 0.5, seed=0))
    assert res.metadata["label_policy"] == "requires_oracle"


def test_scenario_validation():
    with pytest.raises(ValueError):
        Scenario("x", "teleport", ["a"], 0.5, seed=0)
    with pytest.raises(ValueError):
        Scenario("x", "mean_shift", [], 0.5, seed=0)
