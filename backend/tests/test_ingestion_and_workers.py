from datetime import UTC, datetime, timedelta

from app.core.database import get_session_factory
from app.models import Experiment
from app.services.ingestion import TokenBucket
from app.workers.runner import recover_interrupted

from tests.conftest import hdr


def _setup(client, user, project, settings=None):
    pid = project["id"]
    if settings:
        client.patch(
            f"/api/v1/projects/{pid}", json={"alert_settings": settings}, headers=hdr(user)
        )
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "svc", "task": "binary_classification"},
        headers=hdr(user),
    ).json()
    mv = client.post(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions",
        json={"version": "1", "features": ["amount", "email"]},
        headers=hdr(user),
    ).json()
    key = client.post(f"/api/v1/projects/{pid}/api-keys", headers=hdr(user)).json()["key"]
    return pid, mv["id"], {"X-API-Key": key}


def _event(mv, i, **kw):
    return {
        "model_version_id": mv,
        "prediction_id": f"p{i}",
        "timestamp": (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=i)).isoformat(),
        "features": {"amount": i, "email": f"user{i}@x.com"},
        "prediction": i % 2,
        "probabilities": 0.8 if i % 2 else 0.2,
        "latency_ms": 5.0 + i % 3,
        **kw,
    }


def test_ingestion_requires_valid_key(client, user, project):
    _, mv, _ = _setup(client, user, project)
    body = {"events": [_event(mv, 0)]}
    assert client.post("/api/v1/ingest/predictions", json=body).status_code == 401
    assert (
        client.post(
            "/api/v1/ingest/predictions", json=body, headers={"X-API-Key": "dlk_wrong"}
        ).status_code
        == 401
    )


def test_idempotent_ingestion_delayed_labels_and_redaction(client, user, project):
    pid, mv, key = _setup(client, user, project, {"redacted_features": ["email"]})
    events = [_event(mv, i) for i in range(40)]
    r = client.post("/api/v1/ingest/predictions", json={"events": events}, headers=key).json()
    assert r == {"accepted": 40, "duplicates": 0, "labels": 0}
    again = client.post(
        "/api/v1/ingest/predictions", json={"events": events[:5]}, headers=key
    ).json()
    assert again["duplicates"] == 5 and again["accepted"] == 0
    stats = client.get(
        f"/api/v1/projects/{pid}/predictions/stats?model_version_id={mv}", headers=hdr(user)
    ).json()
    assert stats["matched"] == 0 and stats["performance"] is None
    labels = [
        {"model_version_id": mv, "prediction_id": f"p{i}", "label": i % 2} for i in range(30)
    ] + [{"model_version_id": mv, "prediction_id": "late", "label": 1}]
    lr = client.post("/api/v1/ingest/labels", json={"labels": labels}, headers=key).json()
    assert lr["matched_to_predictions"] == 30 and lr["awaiting_prediction"] == 1
    stats = client.get(
        f"/api/v1/projects/{pid}/predictions/stats?model_version_id={mv}", headers=hdr(user)
    ).json()
    assert stats["matched"] == 30
    assert stats["performance"]["metrics"]["accuracy"]["value"] == 1.0
    assert stats["latency_ms"]["p50"] >= 5.0
    from app.models import PredictionEvent

    with get_session_factory()() as db:
        ev = db.query(PredictionEvent).filter_by(model_version_id=mv).first()
        assert "email" not in ev.features


def test_ingestion_rejects_foreign_model_version(client, user, project):
    _, mv, key = _setup(client, user, project)
    r = client.post(
        "/api/v1/ingest/predictions", json={"events": [_event(mv + 9999, 1)]}, headers=key
    )
    assert r.status_code == 404


def test_token_bucket_limits():
    b = TokenBucket()
    b.take(1, 5, per_minute=5)
    try:
        b.take(1, 1, per_minute=5)
        raised = False
    except Exception:
        raised = True
    assert raised


def test_interrupted_experiments_are_failed_not_completed(client, user, project):
    with get_session_factory()() as db:
        from app.models import User

        uid = db.query(User).filter_by(email=user["_email"]).one().id
        exp = Experiment(
            project_id=project["id"],
            user_id=uid,
            type="benchmark",
            status="running",
            config={},
            heartbeat_at=datetime.now(UTC),
        )
        db.add(exp)
        db.commit()
        assert recover_interrupted(db) >= 1
        db.commit()
        db.refresh(exp)
        assert exp.status == "failed" and "Interrupted" in exp.error


def test_concurrency_limit(client, user, project, monkeypatch):
    from app.api.v1 import experiments

    monkeypatch.setattr(experiments, "dispatch", lambda _id: None)  # leave them queued
    pid = project["id"]
    body = {"values": [0.1] * 20}
    codes = [
        client.post(f"/api/v1/projects/{pid}/forecasts", json=body, headers=hdr(user)).status_code
        for _ in range(4)
    ]
    assert codes[:3] == [202, 202, 202] and codes[3] == 429
