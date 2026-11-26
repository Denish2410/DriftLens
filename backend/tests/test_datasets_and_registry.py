import json

import numpy as np

from tests.conftest import hdr, upload_csv


def _ds(client, user, pid, name="ref"):
    return client.post(
        f"/api/v1/projects/{pid}/datasets", json={"name": name}, headers=hdr(user)
    ).json()["id"]


def test_csv_upload_profile_preview(client, user, project):
    pid = project["id"]
    csv = "age,plan,ts,y\n" + "\n".join(
        f"{20 + i % 40},{'pro' if i % 3 else 'basic'},2026-01-{1 + i % 28:02d},{i % 2}"
        for i in range(100)
    )
    r = upload_csv(
        client, user, pid, _ds(client, user, pid), csv, target_column="y", timestamp_column="ts"
    )
    assert r.status_code == 201, r.text
    dv = r.json()
    assert dv["row_count"] == 100 and dv["version"] == 1 and len(dv["sha256"]) == 64
    assert dv["schema"]["plan"]["type"] == "categorical"
    prof = client.get(
        f"/api/v1/projects/{pid}/datasets/versions/{dv['id']}/profile", headers=hdr(user)
    ).json()
    assert prof["features"] == ["age", "plan"]
    prev = client.get(
        f"/api/v1/projects/{pid}/datasets/versions/{dv['id']}/preview?rows=5", headers=hdr(user)
    ).json()
    assert len(prev["rows"]) == 5


def test_json_upload_and_versioning(client, user, project):
    pid = project["id"]
    did = _ds(client, user, pid)
    recs = [{"x": i, "c": "a"} for i in range(30)]
    for expected in (1, 2):
        r = client.post(
            f"/api/v1/projects/{pid}/datasets/{did}/versions",
            files={"file": ("d.json", json.dumps(recs).encode(), "application/json")},
            headers=hdr(user),
        )
        assert r.status_code == 201 and r.json()["version"] == expected


def test_upload_validation(client, user, project):
    pid = project["id"]
    did = _ds(client, user, pid)
    assert upload_csv(client, user, pid, did, "a\n1", filename="x.exe").status_code == 422
    assert upload_csv(client, user, pid, did, "").status_code == 422
    assert upload_csv(client, user, pid, did, "a,a\n1,2\n").status_code == 422
    assert upload_csv(client, user, pid, did, "a,b\n1,2\n", target_column="z").status_code == 422
    big = "a\n" + "1\n" * (2 * 1024 * 1024)
    assert upload_csv(client, user, pid, did, big).status_code == 413
    bad_json = client.post(
        f"/api/v1/projects/{pid}/datasets/{did}/versions",
        files={"file": ("d.json", b'{"a": 1}', "application/json")},
        headers=hdr(user),
    )
    assert bad_json.status_code == 422


def test_path_traversal_filename_is_ignored(client, user, project):
    pid = project["id"]
    r = upload_csv(
        client, user, pid, _ds(client, user, pid), "a\n1\n2\n", filename="../../etc/evil.csv"
    )
    assert r.status_code == 201
    assert ".." not in json.dumps(r.json().get("lineage", {}))


def test_schema_diff_and_demo(client, user, project):
    pid = project["id"]
    did = _ds(client, user, pid)
    a = upload_csv(client, user, pid, did, "x,y\n1,a\n2,b\n").json()
    b = upload_csv(client, user, pid, did, "x,z\nfoo,1\nbar,2\n").json()
    diff = client.get(
        f"/api/v1/projects/{pid}/datasets/versions/{b['id']}/schema-diff?against={a['id']}",
        headers=hdr(user),
    ).json()
    assert diff["missing_columns"] == ["y"] and diff["changed_types"][0]["column"] == "x"
    demo = client.post(
        f"/api/v1/projects/{pid}/datasets/demo?demo=customer_churn&rows=800", headers=hdr(user)
    ).json()
    assert demo["source"] == "demo" and demo["lineage"]["synthetic"] is True


def test_model_registry_metadata_versions_and_promotion(client, user, project):
    pid = project["id"]
    base = f"/api/v1/projects/{pid}/models"
    bad = client.post(
        base,
        json={"name": "m", "task": "regression", "evaluation_metrics": ["vibes"]},
        headers=hdr(user),
    )
    assert bad.status_code == 422
    m = client.post(
        base,
        json={
            "name": "m",
            "task": "regression",
            "evaluation_metrics": ["rmse"],
            "thresholds": {"rmse": 10},
        },
        headers=hdr(user),
    ).json()
    v1 = client.post(
        f"{base}/{m['id']}/versions", json={"version": "1.0", "features": ["a"]}, headers=hdr(user)
    ).json()
    assert v1["source"] == "metadata_only" and v1["artifact_sha256"] is None
    assert (
        client.get(f"{base}/{m['id']}", headers=hdr(user)).json()["active_version_id"] == v1["id"]
    )
    v2 = client.post(
        f"{base}/{m['id']}/versions", json={"version": "1.1", "features": ["a"]}, headers=hdr(user)
    ).json()
    assert (
        client.post(
            f"{base}/{m['id']}/versions",
            json={"version": "1.1", "features": ["a"]},
            headers=hdr(user),
        ).status_code
        == 409
    )
    promoted = client.post(
        f"{base}/{m['id']}/versions/{v2['id']}/promote", headers=hdr(user)
    ).json()
    assert promoted["active_version_id"] == v2["id"]
    archived = client.patch(
        f"{base}/{m['id']}", json={"status": "archived"}, headers=hdr(user)
    ).json()
    assert archived["status"] == "archived"
    assert client.get(base, headers=hdr(user)).json()["total"] == 0
    assert np.isfinite(len(client.get(f"{base}/{m['id']}/versions", headers=hdr(user)).json()))


def test_no_model_file_upload_endpoint(client):
    paths = client.get("/api/v1/openapi.json").json()["paths"]
    for path, ops in paths.items():
        body = json.dumps(ops)
        if "/models" in path:
            assert "multipart/form-data" not in body, path


def test_project_wide_version_listings(client, user, project):
    pid = project["id"]
    did = _ds(client, user, pid, "lst")
    upload_csv(client, user, pid, did, "a,b\n1,2\n")
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "lm", "task": "regression"},
        headers=hdr(user),
    ).json()
    client.post(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions",
        json={"version": "1", "features": ["a"]},
        headers=hdr(user),
    )
    dvs = client.get(f"/api/v1/projects/{pid}/datasets/versions/all", headers=hdr(user)).json()
    assert dvs[0]["dataset_name"] == "lst" and dvs[0]["columns"] == ["a", "b"]
    mvs = client.get(f"/api/v1/projects/{pid}/models/versions/all", headers=hdr(user)).json()
    assert mvs[0]["label"] == "lm 1 (metadata-only)"
