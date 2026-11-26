"""Drift, data quality and performance analyses with incidents and recommendations."""

import numpy as np
import pandas as pd

from tests.conftest import hdr, upload_csv


def _frame(seed, shift=0.0, n=600, noise=0.2):
    rng = np.random.default_rng(seed)
    x = rng.normal(shift, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * x))).astype(int)
    p = np.clip(1 / (1 + np.exp(-2 * x)) + rng.normal(0, noise, n), 0, 1)
    return pd.DataFrame(
        {
            "x": x.round(4),
            "seg": rng.choice(["a", "b"], n),
            "y": y,
            "pred": (p > 0.5).astype(int),
            "p": p.round(4),
        }
    )


def _upload(client, user, pid, name, df):
    did = client.post(
        f"/api/v1/projects/{pid}/datasets", json={"name": name}, headers=hdr(user)
    ).json()["id"]
    r = upload_csv(
        client,
        user,
        pid,
        did,
        df.to_csv(index=False),
        target_column="y",
        prediction_column="pred",
        probability_column="p",
    )
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_drift_analysis_persists_results_and_dedupes_incidents(client, user, project):
    pid = project["id"]
    ref = _upload(client, user, pid, "ref", _frame(0))
    cur = _upload(client, user, pid, "cur", _frame(1, shift=1.0))
    body = {"reference_dataset_version_id": ref, "current_dataset_version_id": cur}
    r = client.post(f"/api/v1/projects/{pid}/drift", json=body, headers=hdr(user))
    assert r.status_code == 201, r.text
    a = r.json()
    assert "x" in a["summary"]["drifted_features"]
    ks = next(
        res
        for f in a["result"]["features"]
        if f["feature"] == "x"
        for res in f["results"]
        if res["detector"] == "ks_test"
    )
    assert ks["details"]["correction"] == "benjamini_hochberg"
    client.post(f"/api/v1/projects/{pid}/drift", json=body, headers=hdr(user))
    inc = client.get(f"/api/v1/projects/{pid}/incidents?type=data_drift", headers=hdr(user)).json()
    assert inc["total"] == 1 and inc["items"][0]["occurrences"] == 2
    hist = client.get(
        f"/api/v1/projects/{pid}/drift/history?feature=x&detector=psi", headers=hdr(user)
    ).json()
    assert len(hist) == 2
    recs = client.get(f"/api/v1/projects/{pid}/recommendations", headers=hdr(user)).json()
    assert any(r["type"] == "investigate_feature" for r in recs["items"])


def test_unknown_detector_rejected(client, user, project):
    pid = project["id"]
    ref = _upload(client, user, pid, "r", _frame(0, n=100))
    r = client.post(
        f"/api/v1/projects/{pid}/drift",
        json={
            "reference_dataset_version_id": ref,
            "current_dataset_version_id": ref,
            "numerical_detectors": ["astrology"],
        },
        headers=hdr(user),
    )
    assert r.status_code == 422


def test_incident_lifecycle(client, user, project):
    pid = project["id"]
    ref = _upload(client, user, pid, "ref", _frame(0))
    cur = _upload(client, user, pid, "cur", _frame(1, shift=1.5))
    client.post(
        f"/api/v1/projects/{pid}/drift",
        json={"reference_dataset_version_id": ref, "current_dataset_version_id": cur},
        headers=hdr(user),
    )
    iid = client.get(f"/api/v1/projects/{pid}/incidents", headers=hdr(user)).json()["items"][0][
        "id"
    ]
    base = f"/api/v1/projects/{pid}/incidents/{iid}"
    assert client.post(
        f"{base}/transition", json={"status": "acknowledged"}, headers=hdr(user)
    ).json()["acknowledged_at"]
    client.post(f"{base}/notes", json={"note": "checking upstream"}, headers=hdr(user))
    client.post(f"{base}/transition", json={"status": "investigating"}, headers=hdr(user))
    done = client.post(
        f"{base}/transition", json={"status": "resolved", "note": "fixed"}, headers=hdr(user)
    ).json()
    assert done["status"] == "resolved"
    assert (
        client.post(
            f"{base}/transition", json={"status": "investigating"}, headers=hdr(user)
        ).status_code
        == 422
    )
    reopened = client.post(f"{base}/transition", json={"status": "open"}, headers=hdr(user))
    assert reopened.json()["status"] == "open"
    kinds = [e["event_type"] for e in client.get(f"{base}/events", headers=hdr(user)).json()]
    assert kinds[0] == "created" and "note" in kinds and kinds.count("transition") == 4


def test_data_quality_analysis(client, user, project):
    pid = project["id"]
    ref_df = _frame(0)
    cur_df = _frame(1).drop(columns=["seg"])
    cur_df.loc[:200, "x"] = np.nan
    ref = _upload(client, user, pid, "ref", ref_df)
    cur = _upload(client, user, pid, "cur", cur_df)
    a = client.post(
        f"/api/v1/projects/{pid}/data-quality",
        json={"reference_dataset_version_id": ref, "current_dataset_version_id": cur},
        headers=hdr(user),
    ).json()
    checks = {i["check"] for i in a["result"]["issues"]}
    assert {"missing_column", "missing_rate_increase"} <= checks
    assert a["summary"]["passed"] is False
    inc = client.get(
        f"/api/v1/projects/{pid}/incidents?type=data_quality_failure", headers=hdr(user)
    ).json()
    assert inc["total"] == 1


def test_performance_analysis_with_reference_comparison(client, user, project):
    pid = project["id"]
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "clf", "task": "binary_classification"},
        headers=hdr(user),
    ).json()
    mv = client.post(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions",
        json={"version": "1", "features": ["x", "seg"], "target_column": "y"},
        headers=hdr(user),
    ).json()
    ref = _upload(client, user, pid, "ref", _frame(0, noise=0.05))
    cur = _upload(client, user, pid, "cur", _frame(1, noise=0.6))
    r = client.post(
        f"/api/v1/projects/{pid}/performance",
        json={
            "model_version_id": mv["id"],
            "current_dataset_version_id": cur,
            "reference_dataset_version_id": ref,
            "subgroup_column": "seg",
            "degradation_tolerance": {"f1": 0.02},
        },
        headers=hdr(user),
    )
    assert r.status_code == 201, r.text
    a = r.json()
    assert a["summary"]["labels_available"] is True
    assert "f1" in a["summary"]["degraded_metrics"]
    assert {g["group"] for g in a["result"]["subgroups"]} == {"a", "b"}
    inc = client.get(
        f"/api/v1/projects/{pid}/incidents?type=performance_degradation", headers=hdr(user)
    ).json()
    assert inc["total"] == 1


def test_performance_without_labels_is_unavailable(client, user, project):
    pid = project["id"]
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "clf2", "task": "binary_classification"},
        headers=hdr(user),
    ).json()
    mv = client.post(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions",
        json={"version": "1", "features": ["x"], "target_column": "y"},
        headers=hdr(user),
    ).json()
    df = _frame(2).astype({"y": float})
    df["y"] = np.nan
    cur = _upload(client, user, pid, "unlabelled", df)
    a = client.post(
        f"/api/v1/projects/{pid}/performance",
        json={"model_version_id": mv["id"], "current_dataset_version_id": cur},
        headers=hdr(user),
    ).json()
    assert a["summary"]["labels_available"] is False
    assert a["summary"]["metrics"] == {}
