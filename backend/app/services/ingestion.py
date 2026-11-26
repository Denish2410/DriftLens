"""Prediction and delayed-label ingestion.

* Idempotent: re-sending a prediction_id for the same model version is a no-op.
* Features listed in the project's ``redacted_features`` are dropped before storage;
  values of ``hashed_features`` are replaced by a salted SHA-256 digest.
* A simple in-process token bucket limits each project's ingestion rate.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import NotFoundError, RateLimited
from app.models import GroundTruthLabel, MLModel, ModelVersion, PredictionEvent, Project


class TokenBucket:
    def __init__(self) -> None:
        self._state: dict[int, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, key: int, cost: int, per_minute: int) -> None:
        now = time.monotonic()
        with self._lock:
            tokens, ts = self._state.get(key, (float(per_minute), now))
            tokens = min(float(per_minute), tokens + (now - ts) * per_minute / 60.0)
            if tokens < cost:
                raise RateLimited("Ingestion rate limit exceeded; retry shortly")
            self._state[key] = (tokens - cost, now)


BUCKET = TokenBucket()


def _version_in_project(db: Session, project: Project, version_id: int) -> ModelVersion:
    mv = db.get(ModelVersion, version_id)
    model = db.get(MLModel, mv.model_id) if mv else None
    if mv is None or model is None or model.project_id != project.id:
        raise NotFoundError(f"Model version {version_id} not found")
    return mv


def _redact(project: Project, features: dict[str, Any]) -> dict[str, Any]:
    settings = project.alert_settings
    drop = set(settings.get("redacted_features", []))
    hashed = set(settings.get("hashed_features", []))
    out = {}
    for k, v in features.items():
        if k in drop:
            continue
        if k in hashed and v is not None:
            v = hashlib.sha256(f"{project.id}:{v}".encode()).hexdigest()[:16]
        out[k] = v
    return out


def ingest_predictions(
    db: Session, project: Project, events: list[dict[str, Any]]
) -> dict[str, int]:
    BUCKET.take(project.id, len(events), get_settings().ingest_rate_limit_per_minute)
    versions: dict[int, ModelVersion] = {}
    accepted = duplicates = labels = 0
    for e in events:
        vid = e["model_version_id"]
        if vid not in versions:
            versions[vid] = _version_in_project(db, project, vid)
        exists = db.scalar(
            select(PredictionEvent.id).where(
                PredictionEvent.model_version_id == vid,
                PredictionEvent.prediction_id == e["prediction_id"],
            )
        )
        if exists:
            duplicates += 1
            continue
        db.add(
            PredictionEvent(
                project_id=project.id,
                model_version_id=vid,
                prediction_id=e["prediction_id"],
                event_time=e["timestamp"],
                features=_redact(project, e["features"]),
                prediction=e["prediction"],
                probabilities=e.get("probabilities"),
                latency_ms=e.get("latency_ms"),
            )
        )
        accepted += 1
        if e.get("actual") is not None:
            labels += _upsert_label(db, project, vid, e["prediction_id"], e["actual"])
        db.flush()
    return {"accepted": accepted, "duplicates": duplicates, "labels": labels}


def _upsert_label(db: Session, project: Project, vid: int, pid: str, label: Any) -> int:
    row = db.scalar(
        select(GroundTruthLabel).where(
            GroundTruthLabel.model_version_id == vid, GroundTruthLabel.prediction_id == pid
        )
    )
    if row is None:
        db.add(
            GroundTruthLabel(
                project_id=project.id, model_version_id=vid, prediction_id=pid, label=label
            )
        )
        return 1
    row.label = label
    return 0


def ingest_labels(db: Session, project: Project, labels: list[dict[str, Any]]) -> dict[str, int]:
    BUCKET.take(project.id, max(1, len(labels) // 10), get_settings().ingest_rate_limit_per_minute)
    matched = unmatched = 0
    seen: set[int] = set()
    for lab in labels:
        vid = lab["model_version_id"]
        if vid not in seen:
            _version_in_project(db, project, vid)
            seen.add(vid)
        has_pred = db.scalar(
            select(PredictionEvent.id).where(
                PredictionEvent.model_version_id == vid,
                PredictionEvent.prediction_id == lab["prediction_id"],
            )
        )
        _upsert_label(db, project, vid, lab["prediction_id"], lab["label"])
        db.flush()
        matched += int(bool(has_pred))
        unmatched += int(not has_pred)
    return {
        "stored": len(labels),
        "matched_to_predictions": matched,
        "awaiting_prediction": unmatched,
    }


def joined_frame(db: Session, version_id: int, limit: int = 100_000):  # type: ignore[no-untyped-def]
    """Predictions left-joined with labels as a DataFrame (label NaN until it arrives)."""
    import pandas as pd

    rows = db.execute(
        select(PredictionEvent, GroundTruthLabel.label)
        .outerjoin(
            GroundTruthLabel,
            (GroundTruthLabel.model_version_id == PredictionEvent.model_version_id)
            & (GroundTruthLabel.prediction_id == PredictionEvent.prediction_id),
        )
        .where(PredictionEvent.model_version_id == version_id)
        .order_by(PredictionEvent.event_time)
        .limit(limit)
    ).all()
    records = []
    for ev, label in rows:
        rec = dict(ev.features)
        rec.update(
            _prediction_id=ev.prediction_id,
            _timestamp=ev.event_time,
            _prediction=ev.prediction,
            _probability=ev.probabilities,
            _latency_ms=ev.latency_ms,
            _actual=label,
        )
        records.append(rec)
    return pd.DataFrame.from_records(records)
