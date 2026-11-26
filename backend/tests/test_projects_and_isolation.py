from tests.conftest import hdr, make_user, upload_csv

CSV = "a,b,y\n" + "\n".join(f"{i},{i % 3},{i % 2}" for i in range(60))


def test_project_crud_and_confirmed_delete(client, user):
    r = client.post("/api/v1/projects", json={"name": "churn-monitor"}, headers=hdr(user))
    pid = r.json()["id"]
    assert (
        client.post(
            "/api/v1/projects", json={"name": "churn-monitor"}, headers=hdr(user)
        ).status_code
        == 409
    )
    upd = client.patch(
        f"/api/v1/projects/{pid}",
        json={"description": "x", "alert_settings": {"cooldown_minutes": 5}},
        headers=hdr(user),
    ).json()
    assert upd["alert_settings"]["cooldown_minutes"] == 5
    assert upd["alert_settings"]["drift_share_threshold"] == 0.3
    listing = client.get("/api/v1/projects?q=churn", headers=hdr(user)).json()
    assert listing["total"] == 1
    assert (
        client.delete(f"/api/v1/projects/{pid}?confirm=wrong", headers=hdr(user)).status_code == 422
    )
    assert (
        client.delete(
            f"/api/v1/projects/{pid}?confirm=churn-monitor", headers=hdr(user)
        ).status_code
        == 204
    )
    assert client.get(f"/api/v1/projects/{pid}", headers=hdr(user)).status_code == 404


def test_cross_user_access_is_denied_everywhere(client, user, project):
    pid = project["id"]
    ds = client.post(
        f"/api/v1/projects/{pid}/datasets", json={"name": "ref"}, headers=hdr(user)
    ).json()
    dv = upload_csv(client, user, pid, ds["id"], CSV, target_column="y").json()
    model = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "m", "task": "binary_classification"},
        headers=hdr(user),
    ).json()
    other = make_user(client)
    for path in (
        f"/api/v1/projects/{pid}",
        f"/api/v1/projects/{pid}/datasets",
        f"/api/v1/projects/{pid}/models/{model['id']}",
        f"/api/v1/projects/{pid}/datasets/versions/{dv['id']}/preview",
        f"/api/v1/projects/{pid}/incidents",
        f"/api/v1/projects/{pid}/experiments",
        f"/api/v1/projects/{pid}/reports",
    ):
        assert client.get(path, headers=hdr(other)).status_code == 404, path
    # other user's own project cannot reference this project's dataset versions
    own = client.post("/api/v1/projects", json={"name": "mine"}, headers=hdr(other)).json()
    r = client.post(
        f"/api/v1/projects/{own['id']}/drift",
        json={"reference_dataset_version_id": dv["id"], "current_dataset_version_id": dv["id"]},
        headers=hdr(other),
    )
    assert r.status_code == 404


def test_overview_and_audit(client, user, project):
    pid = project["id"]
    ov = client.get(f"/api/v1/projects/{pid}/overview", headers=hdr(user)).json()
    assert ov["registered_models"] == 0 and ov["active_incidents"] == 0
    log = client.get(f"/api/v1/projects/{pid}/audit", headers=hdr(user)).json()
    assert log["items"][0]["action"] == "project.create"


def test_api_keys_shown_once_and_revocable(client, user, project):
    pid = project["id"]
    created = client.post(f"/api/v1/projects/{pid}/api-keys?name=sdk", headers=hdr(user)).json()
    assert created["key"].startswith("dlk_")
    listed = client.get(f"/api/v1/projects/{pid}/api-keys", headers=hdr(user)).json()
    assert "key" not in listed[0] and listed[0]["prefix"] == created["key"][:12]
    assert (
        client.delete(
            f"/api/v1/projects/{pid}/api-keys/{created['id']}", headers=hdr(user)
        ).status_code
        == 204
    )


def test_pagination_bounds(client, user):
    assert client.get("/api/v1/projects?size=500", headers=hdr(user)).status_code == 422
    assert client.get("/api/v1/projects?sort=;drop", headers=hdr(user)).status_code == 422
