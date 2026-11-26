"""Incident creation with deduplication, cooldowns and a validated lifecycle."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailed
from app.models import Incident, IncidentEvent, Project

TRANSITIONS = {
    "detected": {"open", "acknowledged", "resolved"},
    "open": {"acknowledged", "investigating", "resolved"},
    "acknowledged": {"investigating", "resolved", "open"},
    "investigating": {"resolved", "acknowledged"},
    "resolved": {"open"},  # reopening
}
DEFAULT_COOLDOWN_MINUTES = 60


def fingerprint(project_id: int, incident_type: str, model_id: int | None, key: str) -> str:
    return hashlib.sha256(f"{project_id}|{incident_type}|{model_id}|{key}".encode()).hexdigest()


def raise_incident(
    db: Session,
    project: Project,
    incident_type: str,
    severity: str,
    title: str,
    key: str,
    evidence: dict[str, Any],
    model_id: int | None = None,
    analysis_id: int | None = None,
    experiment_id: int | None = None,
) -> tuple[Incident, bool]:
    """Create an incident or fold the occurrence into an unresolved duplicate.

    Returns (incident, created). Duplicates of an unresolved incident only bump the
    occurrence counter; a resolved one inside its cooldown window is not re-raised.
    """
    fp = fingerprint(project.id, incident_type, model_id, key)
    now = datetime.now(UTC)
    existing = db.scalar(
        select(Incident)
        .where(Incident.project_id == project.id, Incident.fingerprint == fp)
        .order_by(Incident.id.desc())
    )
    cooldown = timedelta(
        minutes=int(project.alert_settings.get("cooldown_minutes", DEFAULT_COOLDOWN_MINUTES))
    )
    if existing is not None:
        if existing.status != "resolved":
            existing.occurrences += 1
            existing.last_seen_at = now
            existing.evidence = evidence
            db.add(
                IncidentEvent(
                    incident_id=existing.id, event_type="recurred", evidence_snapshot=evidence
                )
            )
            return existing, False
        resolved_at = existing.resolved_at
        if resolved_at is not None and resolved_at.tzinfo is None:
            resolved_at = resolved_at.replace(tzinfo=UTC)
        if resolved_at and now - resolved_at < cooldown:
            return existing, False
    inc = Incident(
        project_id=project.id,
        model_id=model_id,
        type=incident_type,
        severity=severity,
        status="open",
        title=title[:300],
        fingerprint=fp,
        evidence=evidence,
        source_analysis_id=analysis_id,
        source_experiment_id=experiment_id,
        first_seen_at=now,
        last_seen_at=now,
    )
    db.add(inc)
    db.flush()
    db.add(
        IncidentEvent(
            incident_id=inc.id, event_type="created", to_status="open", evidence_snapshot=evidence
        )
    )
    return inc, True


def transition(
    db: Session, incident: Incident, to_status: str, actor_id: int, note: str = ""
) -> Incident:
    if to_status not in TRANSITIONS.get(incident.status, set()):
        raise ValidationFailed(f"Cannot move incident from {incident.status} to {to_status}")
    now = datetime.now(UTC)
    if to_status == "acknowledged":
        incident.acknowledged_at = now
    if to_status == "resolved":
        incident.resolved_at = now
    if to_status == "open":
        incident.resolved_at = None
    db.add(
        IncidentEvent(
            incident_id=incident.id,
            actor_id=actor_id,
            event_type="transition",
            from_status=incident.status,
            to_status=to_status,
            note=note,
            evidence_snapshot=incident.evidence,
        )
    )
    incident.status = to_status
    return incident


def add_note(db: Session, incident: Incident, actor_id: int, note: str) -> None:
    db.add(IncidentEvent(incident_id=incident.id, actor_id=actor_id, event_type="note", note=note))
