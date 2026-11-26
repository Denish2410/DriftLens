from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Path, Query
from sqlalchemy import select

from app.api.deps import DB, CurrentUser, OwnedProject
from app.models import Incident, IncidentEvent, RecommendationRecord
from app.repositories.scoped import get_incident, get_scoped, paginate
from app.schemas.common import Page, PageParams
from app.schemas.operations import (
    IncidentEventOut,
    IncidentNote,
    IncidentOut,
    IncidentTransition,
    RecommendationOut,
)
from app.services import audit
from app.services import incidents as svc

router = APIRouter(prefix="/projects/{project_id}", tags=["incidents"])


@router.get("/incidents", response_model=Page[IncidentOut])
def list_incidents(
    project: OwnedProject,
    db: DB,
    p: PageParams = Depends(),
    status: str | None = Query(None, max_length=20),
    severity: str | None = Query(None, max_length=20),
    type: str | None = Query(None, max_length=40),
) -> dict[str, Any]:
    stmt = select(Incident).where(Incident.project_id == project.id)
    for col, val in (
        (Incident.status, status),
        (Incident.severity, severity),
        (Incident.type, type),
    ):
        if val:
            stmt = stmt.where(col == val)
    return paginate(db, stmt, p.page, p.size, p.sort, Incident)


@router.get("/incidents/{incident_id}", response_model=IncidentOut)
def get_one(incident_id: int, project: OwnedProject, db: DB) -> Incident:
    return get_incident(db, incident_id, project.id)


@router.get("/incidents/{incident_id}/events", response_model=list[IncidentEventOut])
def events(incident_id: int, project: OwnedProject, db: DB) -> list[IncidentEvent]:
    get_incident(db, incident_id, project.id)
    return list(
        db.scalars(
            select(IncidentEvent)
            .where(IncidentEvent.incident_id == incident_id)
            .order_by(IncidentEvent.id)
        )
    )


@router.post("/incidents/{incident_id}/transition", response_model=IncidentOut)
def transition(
    incident_id: int, body: IncidentTransition, project: OwnedProject, user: CurrentUser, db: DB
) -> Incident:
    inc = svc.transition(
        db, get_incident(db, incident_id, project.id), body.status, user.id, body.note
    )
    audit.record(
        db, f"incident.{body.status}", "incident", inc.id, user_id=user.id, project_id=project.id
    )
    return inc


@router.post("/incidents/{incident_id}/notes", response_model=IncidentOut)
def add_note(
    incident_id: int, body: IncidentNote, project: OwnedProject, user: CurrentUser, db: DB
) -> Incident:
    inc = get_incident(db, incident_id, project.id)
    svc.add_note(db, inc, user.id, body.note)
    return inc


@router.get("/recommendations", response_model=Page[RecommendationOut])
def recommendations(
    project: OwnedProject,
    db: DB,
    p: PageParams = Depends(),
    status: str = Query("open", pattern="^(open|accepted|dismissed|all)$"),
) -> dict[str, Any]:
    stmt = select(RecommendationRecord).where(RecommendationRecord.project_id == project.id)
    if status != "all":
        stmt = stmt.where(RecommendationRecord.status == status)
    return paginate(db, stmt, p.page, p.size, p.sort, RecommendationRecord)


@router.post("/recommendations/{rec_id}/{action}", response_model=RecommendationOut)
def update_recommendation(
    rec_id: int,
    project: OwnedProject,
    user: CurrentUser,
    db: DB,
    action: str = Path(..., pattern="^(accept|dismiss)$"),
) -> RecommendationRecord:
    rec = get_scoped(db, RecommendationRecord, rec_id, project.id, "Recommendation")
    rec.status = "accepted" if action == "accept" else "dismissed"
    audit.record(
        db,
        f"recommendation.{action}",
        "recommendation",
        rec.id,
        user_id=user.id,
        project_id=project.id,
    )
    return rec
