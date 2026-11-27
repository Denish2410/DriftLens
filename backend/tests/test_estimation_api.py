"""Calibration profiles and label-free estimates through the API."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tests.conftest import hdr, make_user, upload_csv

FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "usage_hours",
    "contract",
    "payment_method",
]


@pytest.fixture
def trained(client, user, project):
    pid = project["id"]
    dv = client.post(
        f"/api/v1/projects/{pid}/datasets/demo?demo=customer_churn&rows=4000", headers=hdr(user)
    ).json()
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "churn", "task": "binary_classification"},
        headers=hdr(user),
    ).json()
    exp = client.post(
        f"/api/v1/projects/{pid}/retraining",
        json={
            "model_id": m["id"],
            "dataset_version_id": dv["id"],
            "algorithm": "logistic_regression",
            "features": FEATURES,
            "categorical_features": ["contract", "payment_method"],
            "target_column": "churned",
            "version": "v1",
            "test_size": 0.4,
        },
        headers=hdr(user),
    ).json()
    e = client.get(f"/api/v1/projects/{pid}/experiments/{exp['id']}", headers=hdr(user)).json()
    assert e["status"] == "completed", e["error"]
    return pid, e["summary"]["model_version_id"], dv


def _profile(client, user, pid, mv, dv_id, **kw):
    return client.post(
        f"/api/v1/projects/{pid}/calibration-profiles",
        json={"model_version_id": mv, "dataset_version_id": dv_id, **kw},
        headers=hdr(user),
    )


def test_profile_uses_only_the_training_holdout(client, user, trained):
    pid, mv, dv = trained
    r = _profile(client, user, pid, mv, dv["id"], seed=3)
    assert r.status_code == 201, r.text
    prof = r.json()
    assert prof["status"] == "ok"
    assert prof["leakage_guard"]["strategy"] == "training_holdout_split"
    assert prof["reference_rows"] == 1600  # 40% of 4000, never the training rows
    split = prof["profile"]["split"]
    assert split["fit_rows"] + split["validation_rows"] == 1600
    assert prof["reportable"] is False and "synthetic" in prof["non_reportable_reason"]
    assert prof["profile"]["validation"]["calibrated"]["ece"] < 0.1


def test_estimate_on_new_data_is_labelled_estimated_with_measured_comparison(client, user, trained):
    pid, mv, dv = trained
    _profile(client, user, pid, mv, dv["id"])
    prod = client.post(
        f"/api/v1/projects/{pid}/datasets/demo?demo=customer_churn&rows=3000&seed=9",
        headers=hdr(user),
    ).json()
    r = client.post(
        f"/api/v1/projects/{pid}/performance-estimates",
        json={"model_version_id": mv, "dataset_version_id": prod["id"]},
        headers=hdr(user),
    )
    assert r.status_code == 201, r.text
    est = r.json()
    assert est["kind"] == "estimated" and est["metric"] == "accuracy"
    assert est["interval_low"] <= est["value"] <= est["interval_high"]
    assert est["measured_rows"] == 3000 and est["measured_value"] is not None
    assert abs(est["value"] - est["measured_value"]) < 0.04
    assert est["reportable"] is False
    assert est["non_reportable_reason"].count("synthetic") == 1  # reasons are not repeated
    assert est["result"]["assumptions"] and "calibration" in est["result"]
    hist = client.get(
        f"/api/v1/projects/{pid}/performance-estimates?model_version_id={mv}", headers=hdr(user)
    ).json()
    assert hist["total"] == 1 and hist["items"][0]["id"] == est["id"]


def test_missing_profile_gives_unavailable(client, user, trained):
    pid, mv, dv = trained
    est = client.post(
        f"/api/v1/projects/{pid}/performance-estimates",
        json={"model_version_id": mv, "dataset_version_id": dv["id"]},
        headers=hdr(user),
    ).json()
    assert est["kind"] == "unavailable" and est["value"] is None
    assert "calibration profile" in est["result"]["reason"]


def test_unsupported_tasks_and_missing_inputs(client, user, project):
    pid = project["id"]
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "reg", "task": "regression"},
        headers=hdr(user),
    ).json()
    mv = client.post(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions",
        json={"version": "1", "features": ["a"]},
        headers=hdr(user),
    ).json()
    did = client.post(
        f"/api/v1/projects/{pid}/datasets", json={"name": "r"}, headers=hdr(user)
    ).json()["id"]
    dv = upload_csv(client, user, pid, did, "a,y\n1,0\n2,1\n", target_column="y").json()
    r = _profile(client, user, pid, mv["id"], dv["id"])
    assert r.status_code == 422 and "binary classifiers only" in r.json()["error"]["message"]


def _external(client, user, pid, n=1200, seed=0, prob_col=True):
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 2, n)
    df = pd.DataFrame(
        {"x": rng.normal(size=n), "p": p.round(5), "y": (rng.random(n) < p).astype(int)}
    )
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": f"ext{seed}", "task": "binary_classification"},
        headers=hdr(user),
    ).json()
    mv = client.post(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions",
        json={"version": "1", "features": ["x"], "target_column": "y"},
        headers=hdr(user),
    ).json()
    did = client.post(
        f"/api/v1/projects/{pid}/datasets", json={"name": f"ref{seed}"}, headers=hdr(user)
    ).json()["id"]
    roles = {"target_column": "y"}
    if prob_col:
        roles["probability_column"] = "p"
    dv = upload_csv(client, user, pid, did, df.to_csv(index=False), **roles).json()
    return mv["id"], dv["id"], p


def test_metadata_only_version_with_uploaded_probabilities(client, user, project):
    pid = project["id"]
    mv, dv, _ = _external(client, user, pid)
    prof = _profile(client, user, pid, mv, dv, method="platt").json()
    assert prof["status"] == "ok" and prof["reportable"] is True
    assert prof["leakage_guard"]["strategy"] == "external_predictions"
    mv2, dv2, _ = _external(client, user, pid, seed=1, prob_col=False)
    r = _profile(client, user, pid, mv2, dv2)
    assert r.status_code == 422 and "probability column" in r.json()["error"]["message"]


def test_estimate_from_ingested_predictions_and_explicit_non_reportable(client, user, project):
    pid = project["id"]
    mv, dv, _ = _external(client, user, pid, seed=4)
    prof = _profile(client, user, pid, mv, dv).json()
    key = client.post(f"/api/v1/projects/{pid}/api-keys", headers=hdr(user)).json()["key"]
    rng = np.random.default_rng(11)
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    events = []
    for i in range(400):
        p = float(rng.beta(2, 2))
        events.append(
            {
                "model_version_id": mv,
                "prediction_id": f"e{i}",
                "timestamp": (t0 + timedelta(minutes=i)).isoformat(),
                "features": {"x": 0.0},
                "prediction": int(p >= 0.5),
                "probabilities": p,
                **({"actual": int(rng.random() < p)} if i < 100 else {}),
            }
        )
    client.post("/api/v1/ingest/predictions", json={"events": events}, headers={"X-API-Key": key})
    est = client.post(
        f"/api/v1/projects/{pid}/performance-estimates",
        json={
            "model_version_id": mv,
            "source": "ingested",
            "calibration_profile_id": prof["id"],
            "window_start": t0.isoformat(),
            "window_end": (t0 + timedelta(hours=10)).isoformat(),
            "non_reportable": True,
        },
        headers=hdr(user),
    ).json()
    assert est["kind"] == "estimated" and est["sample_size"] == 400
    assert est["measured_rows"] == 100  # labels arrived for a quarter of the window
    assert est["reportable"] is False and "test output" in est["non_reportable_reason"]
    empty = client.post(
        f"/api/v1/projects/{pid}/performance-estimates",
        json={"model_version_id": mv, "source": "ingested", "window_start": "2030-01-01T00:00:00Z"},
        headers=hdr(user),
    ).json()
    assert empty["kind"] == "unavailable"


def test_profile_from_too_little_data_is_stored_as_unavailable(client, user, project):
    pid = project["id"]
    mv, dv, _ = _external(client, user, pid, n=80, seed=7)
    prof = _profile(client, user, pid, mv, dv).json()
    assert prof["status"] == "unavailable" and "at least" in prof["profile"]["reason"]
    est = client.post(
        f"/api/v1/projects/{pid}/performance-estimates",
        json={
            "model_version_id": mv,
            "dataset_version_id": dv,
            "calibration_profile_id": prof["id"],
        },
        headers=hdr(user),
    ).json()
    assert est["kind"] == "unavailable"


def test_estimates_are_isolated_between_users(client, user, project):
    pid = project["id"]
    mv, dv, _ = _external(client, user, pid, seed=8)
    prof = _profile(client, user, pid, mv, dv).json()
    other = make_user(client)
    assert (
        client.get(
            f"/api/v1/projects/{pid}/calibration-profiles/{prof['id']}", headers=hdr(other)
        ).status_code
        == 404
    )
    own = client.post("/api/v1/projects", json={"name": "other"}, headers=hdr(other)).json()
    r = client.post(
        f"/api/v1/projects/{own['id']}/performance-estimates",
        json={"model_version_id": mv, "dataset_version_id": dv},
        headers=hdr(other),
    )
    assert r.status_code == 404


def test_profile_from_another_version_is_rejected(client, user, project):
    pid = project["id"]
    mv_a, dv_a, _ = _external(client, user, pid, seed=12)
    mv_b, _, _ = _external(client, user, pid, seed=13)
    prof = _profile(client, user, pid, mv_a, dv_a).json()
    r = client.post(
        f"/api/v1/projects/{pid}/performance-estimates",
        json={
            "model_version_id": mv_b,
            "dataset_version_id": dv_a,
            "calibration_profile_id": prof["id"],
        },
        headers=hdr(user),
    )
    assert r.status_code == 422
