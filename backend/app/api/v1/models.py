from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, status
from sqlalchemy import select

from app.api.deps import DB, CurrentUser, OwnedProject
from app.core.errors import ConflictError, ValidationFailed
from app.models import MLModel, ModelVersion
from app.repositories.scoped import get_dataset_version, get_model, paginate
from app.schemas.common import Page, PageParams
from app.schemas.resources import (
    MetadataVersionIn,
    ModelIn,
    ModelOut,
    ModelUpdate,
    ModelVersionOut,
)
from app.services import audit
from app.services.registry import promote
from ml_engine.performance.metrics import HIGHER_IS_BETTER

router = APIRouter(prefix="/projects/{project_id}/models", tags=["model registry"])


def _check_metrics(metrics: list[str], thresholds: dict[str, float]) -> None:
    unknown = [m for m in [*metrics, *thresholds] if m not in HIGHER_IS_BETTER]
    if unknown:
        raise ValidationFailed(f"unsupported metrics: {unknown}")


@router.get("", response_model=Page[ModelOut])
def list_models(
    project: OwnedProject, db: DB, p: PageParams = Depends(), include_archived: bool = False
) -> dict[str, Any]:
    stmt = select(MLModel).where(MLModel.project_id == project.id)
    if not include_archived:
        stmt = stmt.where(MLModel.status == "active")
    return paginate(db, stmt, p.page, p.size, p.sort, MLModel)


@router.post("", response_model=ModelOut, status_code=status.HTTP_201_CREATED)
def register_model(body: ModelIn, project: OwnedProject, user: CurrentUser, db: DB) -> MLModel:
    _check_metrics(body.evaluation_metrics, body.thresholds)
    if db.scalar(
        select(MLModel.id).where(MLModel.project_id == project.id, MLModel.name == body.name)
    ):
        raise ConflictError("A model with this name already exists in the project")
    model = MLModel(project_id=project.id, **body.model_dump())
    db.add(model)
    db.flush()
    audit.record(db, "model.register", "model", model.id, user_id=user.id, project_id=project.id)
    return model


@router.get("/versions/all")
def all_versions(project: OwnedProject, db: DB) -> list[dict[str, Any]]:
    """Every model version in the project (newest first) for selectors."""
    rows = db.execute(
        select(ModelVersion, MLModel.name, MLModel.task)
        .join(MLModel, MLModel.id == ModelVersion.model_id)
        .where(MLModel.project_id == project.id)
        .order_by(ModelVersion.id.desc())
        .limit(500)
    ).all()
    return [
        {
            "id": mv.id,
            "model_id": mv.model_id,
            "model_name": name,
            "task": task,
            "version": mv.version,
            "source": mv.source,
            "features": mv.features,
            "target_column": mv.target_column,
            "label": f"{name} {mv.version} ({mv.source.replace('_', '-')})",
        }
        for mv, name, task in rows
    ]


@router.get("/{model_id}", response_model=ModelOut)
def get_one(model_id: int, project: OwnedProject, db: DB) -> MLModel:
    return get_model(db, model_id, project.id)


@router.patch("/{model_id}", response_model=ModelOut)
def update_model(
    model_id: int, body: ModelUpdate, project: OwnedProject, user: CurrentUser, db: DB
) -> MLModel:
    model = get_model(db, model_id, project.id)
    data = body.model_dump(exclude_none=True)
    _check_metrics(data.get("evaluation_metrics", []), data.get("thresholds", {}))
    for k, v in data.items():
        setattr(model, k, v)
    audit.record(
        db,
        "model.update",
        "model",
        model.id,
        user_id=user.id,
        project_id=project.id,
        details={"fields": sorted(data)},
    )
    return model


@router.get("/{model_id}/versions", response_model=list[ModelVersionOut])
def list_versions(model_id: int, project: OwnedProject, db: DB) -> list[ModelVersion]:
    get_model(db, model_id, project.id)
    return list(
        db.scalars(
            select(ModelVersion)
            .where(ModelVersion.model_id == model_id)
            .order_by(ModelVersion.id.desc())
        )
    )


@router.post(
    "/{model_id}/versions", response_model=ModelVersionOut, status_code=status.HTTP_201_CREATED
)
def register_metadata_version(
    model_id: int, body: MetadataVersionIn, project: OwnedProject, user: CurrentUser, db: DB
) -> ModelVersion:
    """Register an external model version for metadata-only monitoring.

    No model file is accepted: DriftLens never deserialises uploaded pickle/joblib
    artifacts. Executable versions are produced by the Retraining Studio.
    """
    model = get_model(db, model_id, project.id)
    if db.scalar(
        select(ModelVersion.id).where(
            ModelVersion.model_id == model.id, ModelVersion.version == body.version
        )
    ):
        raise ConflictError("This version already exists")
    bad = [c for c in body.categorical_features if c not in body.features]
    if bad:
        raise ValidationFailed(f"categorical features must be listed in features: {bad}")
    if body.reference_dataset_version_id:
        dv = get_dataset_version(db, body.reference_dataset_version_id, project.id)
        missing = [f for f in body.features if f not in dv.schema]
        if missing:
            raise ValidationFailed(f"reference dataset lacks features: {missing}")
    mv = ModelVersion(model_id=model.id, source="metadata_only", **body.model_dump())
    db.add(mv)
    db.flush()
    if model.active_version_id is None:
        model.active_version_id = mv.id
    audit.record(
        db, "model_version.register", "model_version", mv.id, user_id=user.id, project_id=project.id
    )
    return mv


@router.post("/{model_id}/versions/{version_id}/promote", response_model=ModelOut)
def promote_version(
    model_id: int, version_id: int, project: OwnedProject, user: CurrentUser, db: DB
) -> MLModel:
    """Explicitly make a version active. Candidates are never promoted automatically."""
    model = get_model(db, model_id, project.id)
    mv = db.get(ModelVersion, version_id)
    if mv is None or mv.model_id != model.id:
        raise ValidationFailed("version does not belong to this model")
    return promote(db, model, mv, user.id)
