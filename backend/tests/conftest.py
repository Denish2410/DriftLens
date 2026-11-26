"""Backend test fixtures.

Uses DRIFTLENS_TEST_DATABASE_URL (PostgreSQL in CI) or a temporary SQLite file.
Never connects to a non-test database: the URL must contain "test" or be SQLite.
Experiments run synchronously so tests are deterministic.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="driftlens-test-"))
_url = os.environ.get("DRIFTLENS_TEST_DATABASE_URL") or f"sqlite:///{_tmp / 'test.db'}"
assert _url.startswith("sqlite") or "test" in _url, "refusing to run tests on a non-test DB"
os.environ.update(
    {
        "DRIFTLENS_DATABASE_URL": _url,
        "DRIFTLENS_SECRET_KEY": "test-secret-key-that-is-definitely-long-enough",
        "DRIFTLENS_ENVIRONMENT": "test",
        "DRIFTLENS_STORAGE_DIR": str(_tmp / "storage"),
        "DRIFTLENS_MAX_UPLOAD_MB": "2",
        "DRIFTLENS_JOB_BACKEND": "thread",
        "DRIFTLENS_LOG_LEVEL": "WARNING",
    }
)

import app.models  # noqa: E402,F401
import pytest  # noqa: E402
from app.core.database import Base, get_engine  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _schema() -> Iterator[None]:
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture(autouse=True)
def _sync_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api.v1 import experiments
    from app.workers import runner

    monkeypatch.setattr(experiments, "dispatch", runner.execute)
    monkeypatch.setattr(runner, "dispatch", runner.execute)


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    from app.main import app

    with TestClient(app) as c:
        yield c


_counter = iter(range(10_000))


def make_user(client: TestClient) -> dict[str, str]:
    email = f"user{next(_counter)}@example.com"
    password = "Sufficient-Pass-123"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert r.status_code == 201, r.text
    tok = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()
    return {
        "Authorization": f"Bearer {tok['access_token']}",
        "_refresh": tok["refresh_token"],
        "_email": email,
        "_password": password,
    }


def hdr(user: dict[str, str]) -> dict[str, str]:
    return {"Authorization": user["Authorization"]}


@pytest.fixture
def user(client: TestClient) -> dict[str, str]:
    return make_user(client)


@pytest.fixture
def project(client: TestClient, user: dict[str, str]) -> dict[str, object]:
    r = client.post("/api/v1/projects", json={"name": f"proj-{next(_counter)}"}, headers=hdr(user))
    assert r.status_code == 201, r.text
    return r.json()


def upload_csv(
    client: TestClient,
    user: dict[str, str],
    project_id: int,
    dataset_id: int,
    content: str,
    filename: str = "data.csv",
    **roles: str,
) -> dict[str, object]:
    r = client.post(
        f"/api/v1/projects/{project_id}/datasets/{dataset_id}/versions",
        files={"file": (filename, content.encode(), "text/csv")},
        data=roles,
        headers=hdr(user),
    )
    return r
