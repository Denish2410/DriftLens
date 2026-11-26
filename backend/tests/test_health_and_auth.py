from tests.conftest import hdr, make_user


def test_health_and_readiness(client):
    assert client.get("/api/v1/health").json()["status"] == "ok"
    r = client.get("/api/v1/ready")
    assert r.status_code == 200 and r.json()["checks"] == {"database": "ok", "storage": "ok"}
    assert "x-request-id" in r.headers


def test_openapi_is_versioned(client):
    paths = client.get("/api/v1/openapi.json").json()["paths"]
    assert all(p.startswith("/api/v1/") for p in paths)


def test_register_login_me(client):
    u = make_user(client)
    me = client.get("/api/v1/auth/me", headers=hdr(u)).json()
    assert me["email"] == u["_email"]
    assert "password_hash" not in me


def test_duplicate_and_weak_registration(client):
    u = make_user(client)
    dup = client.post(
        "/api/v1/auth/register", json={"email": u["_email"], "password": "Another-Pass-999"}
    )
    assert dup.status_code == 409
    weak = client.post(
        "/api/v1/auth/register", json={"email": "weak@example.com", "password": "aaaaaaaaaaaa"}
    )
    assert weak.status_code == 422
    assert weak.json()["error"]["code"] == "validation_error"


def test_wrong_password_and_missing_token(client):
    u = make_user(client)
    r = client.post("/api/v1/auth/login", json={"email": u["_email"], "password": "nope-nope-1"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert client.get("/api/v1/auth/me").status_code == 401
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": "Bearer junk"}).status_code == 401
    )


def test_refresh_and_logout_revokes_tokens(client):
    u = make_user(client)
    r = client.post("/api/v1/auth/refresh", json={"refresh_token": u["_refresh"]})
    assert r.status_code == 200
    # access token cannot be used as refresh token
    access = u["Authorization"].split()[1]
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": access}).status_code == 401
    assert client.post("/api/v1/auth/logout", headers=hdr(u)).status_code == 204
    assert client.get("/api/v1/auth/me", headers=hdr(u)).status_code == 401
    assert (
        client.post("/api/v1/auth/refresh", json={"refresh_token": u["_refresh"]}).status_code
        == 401
    )


def test_settings_and_password_change(client):
    u = make_user(client)
    r = client.patch(
        "/api/v1/auth/me/settings", json={"theme": "dark", "full_name": "Ada"}, headers=hdr(u)
    )
    assert r.json()["settings"]["theme"] == "dark" and r.json()["full_name"] == "Ada"
    bad = client.post(
        "/api/v1/auth/me/password",
        json={"current_password": "wrong-pass-1", "new_password": "New-Pass-12345"},
        headers=hdr(u),
    )
    assert bad.status_code == 401
    ok = client.post(
        "/api/v1/auth/me/password",
        json={"current_password": u["_password"], "new_password": "New-Pass-12345"},
        headers=hdr(u),
    )
    assert ok.status_code == 204
    assert (
        client.post(
            "/api/v1/auth/login", json={"email": u["_email"], "password": "New-Pass-12345"}
        ).status_code
        == 200
    )
