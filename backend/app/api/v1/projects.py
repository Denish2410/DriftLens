from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import func, select

from app.api.deps import DB, CurrentUser, OwnedProject
from app.core.errors import ConflictError, ValidationFailed
from app.core.security import generate_api_key
from app.models import (
    Analysis,
    ApiKey,
    AuditEvent,
    Experiment,
    Incident,
    MLModel,
    Project,
)
from app.repositories.scoped import get_scoped, paginate
from app.schemas.common import Page, PageParams
from app.schemas.resources import ApiKeyCreated, ApiKeyOut, ProjectIn, ProjectOut, ProjectUpdate
from app.services import audit

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("", response_model=Page[ProjectOut])
def list_projects(
    user: CurrentUser,
    db: DB,
    p: PageParams = Depends(),
    q: str | None = Query(None, max_length=100),
) -> dict[str, Any]:
    stmt = select(Project).where(Project.owner_id == user.id)
    if q:
        stmt = stmt.where(Project.name.ilike(f"%{q}%"))
    return paginate(db, stmt, p.page, p.size, p.sort, Project)


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectIn, user: CurrentUser, db: DB) -> Project:
    if db.scalar(select(Project.id).where(Project.owner_id == user.id, Project.name == body.name)):
        raise ConflictError("You already have a project with this name")
    project = Project(
        owner_id=user.id,
        name=body.name,
        description=body.description,
        alert_settings={"drift_share_threshold": 0.3, "cooldown_minutes": 60},
    )
    db.add(project)
    db.flush()
    audit.record(
        db, "project.create", "project", project.id, user_id=user.id, project_id=project.id
    )
    return project


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project: OwnedProject) -> Project:
    return project


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(
    body: ProjectUpdate, project: OwnedProject, user: CurrentUser, db: DB
) -> Project:
    data = body.model_dump(exclude_none=True)
    if (
        "name" in data
        and data["name"] != project.name
        and db.scalar(
            select(Project.id).where(Project.owner_id == user.id, Project.name == data["name"])
        )
    ):
        raise ConflictError("You already have a project with this name")
    if "alert_settings" in data:
        share = data["alert_settings"].get("drift_share_threshold")
        if share is not None and not 0 < float(share) <= 1:
            raise ValidationFailed("drift_share_threshold must be in (0, 1]")
        data["alert_settings"] = {**project.alert_settings, **data["alert_settings"]}
    for k, v in data.items():
        setattr(project, k, v)
    audit.record(
        db,
        "project.update",
        "project",
        project.id,
        user_id=user.id,
        project_id=project.id,
        details={"fields": sorted(data)},
    )
    return project


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project: OwnedProject,
    user: CurrentUser,
    db: DB,
    confirm: str = Query(..., description="Must equal the project name"),
) -> None:
    if confirm != project.name:
        raise ValidationFailed("Confirmation does not match the project name")
    audit.record(
        db, "project.delete", "project", project.id, user_id=user.id, details={"name": project.name}
    )
    db.delete(project)


@router.get("/{project_id}/overview")
def overview(project: OwnedProject, db: DB) -> dict[str, Any]:
    pid = project.id
    models = list(
        db.scalars(select(MLModel).where(MLModel.project_id == pid, MLModel.status == "active"))
    )
    open_by_model = dict(
        db.execute(
            select(Incident.model_id, func.count())
            .where(Incident.project_id == pid, Incident.status != "resolved")
            .group_by(Incident.model_id)
        ).all()
    )
    recent = list(
        db.scalars(
            select(Analysis)
            .where(Analysis.project_id == pid)
            .order_by(Analysis.id.desc())
            .limit(10)
        )
    )
    exp_counts = dict(
        db.execute(
            select(Experiment.status, func.count())
            .where(Experiment.project_id == pid)
            .group_by(Experiment.status)
        ).all()
    )
    stress_fail = list(
        db.scalars(
            select(Incident)
            .where(Incident.project_id == pid, Incident.type == "stress_test_failure")
            .order_by(Incident.id.desc())
            .limit(5)
        )
    )
    return {
        "registered_models": len(models),
        "models_requiring_investigation": sum(1 for m in models if open_by_model.get(m.id)),
        "healthy_models": sum(1 for m in models if not open_by_model.get(m.id)),
        "active_incidents": sum(open_by_model.values()),
        "recent_drift_events": [
            {
                "analysis_id": a.id,
                "created_at": a.created_at,
                "drifted_features": a.summary.get("drifted_features", []),
            }
            for a in recent
            if a.kind == "drift" and a.summary.get("features_drifted")
        ],
        "recent_performance": [
            {
                "analysis_id": a.id,
                "created_at": a.created_at,
                "metrics": a.summary.get("metrics"),
                "degraded": a.summary.get("degraded_metrics"),
            }
            for a in recent
            if a.kind == "performance"
        ],
        "experiment_activity": exp_counts,
        "recent_stress_failures": [
            {"incident_id": i.id, "title": i.title, "created_at": i.created_at} for i in stress_fail
        ],
        "note": "Health is derived from unresolved incidents; a model with no analyses yet "
        "counts as healthy only in the sense that nothing has been flagged.",
    }


@router.get("/{project_id}/audit")
def audit_log(project: OwnedProject, db: DB, p: PageParams = Depends()) -> dict[str, Any]:
    page = paginate(
        db,
        select(AuditEvent).where(AuditEvent.project_id == project.id),
        p.page,
        p.size,
        p.sort,
        AuditEvent,
    )
    page["items"] = [
        {
            "id": e.id,
            "action": e.action,
            "entity_type": e.entity_type,
            "entity_id": e.entity_id,
            "details": e.details,
            "created_at": e.created_at,
        }
        for e in page["items"]
    ]
    return page


@router.get("/{project_id}/api-keys", response_model=list[ApiKeyOut])
def list_keys(project: OwnedProject, db: DB) -> list[ApiKey]:
    return list(db.scalars(select(ApiKey).where(ApiKey.project_id == project.id)))


@router.post(
    "/{project_id}/api-keys", response_model=ApiKeyCreated, status_code=status.HTTP_201_CREATED
)
def create_key(
    project: OwnedProject, user: CurrentUser, db: DB, name: str = Query("default", max_length=100)
) -> dict[str, Any]:
    raw, prefix, digest = generate_api_key()
    key = ApiKey(project_id=project.id, name=name, prefix=prefix, key_hash=digest)
    db.add(key)
    db.flush()
    audit.record(db, "api_key.create", "api_key", key.id, user_id=user.id, project_id=project.id)
    return {**ApiKeyOut.model_validate(key).model_dump(), "key": raw}


@router.delete("/{project_id}/api-keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
def revoke_key(key_id: int, project: OwnedProject, user: CurrentUser, db: DB) -> None:
    key = get_scoped(db, ApiKey, key_id, project.id, "API key")
    key.revoked_at = datetime.now(UTC)
    audit.record(db, "api_key.revoke", "api_key", key.id, user_id=user.id, project_id=project.id)
