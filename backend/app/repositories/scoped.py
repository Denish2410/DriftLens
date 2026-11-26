"""Project-scoped data access. Every lookup filters by project id, so an id that
belongs to another project behaves exactly like a missing one."""

from __future__ import annotations

from typing import Any, TypeVar

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.models import (
    Dataset,
    DatasetVersion,
    Experiment,
    Incident,
    MLModel,
    ModelVersion,
)

T = TypeVar("T")


def get_scoped(db: Session, model: type[T], obj_id: int, project_id: int, label: str) -> T:
    obj = db.get(model, obj_id)
    if obj is None or getattr(obj, "project_id", None) != project_id:
        raise NotFoundError(f"{label} not found")
    return obj


def get_model(db: Session, model_id: int, project_id: int) -> MLModel:
    return get_scoped(db, MLModel, model_id, project_id, "Model")


def get_model_version(db: Session, version_id: int, project_id: int) -> ModelVersion:
    mv = db.get(ModelVersion, version_id)
    if mv is None:
        raise NotFoundError("Model version not found")
    get_model(db, mv.model_id, project_id)
    return mv


def get_dataset(db: Session, dataset_id: int, project_id: int) -> Dataset:
    return get_scoped(db, Dataset, dataset_id, project_id, "Dataset")


def get_dataset_version(db: Session, version_id: int, project_id: int) -> DatasetVersion:
    dv = db.get(DatasetVersion, version_id)
    if dv is None:
        raise NotFoundError("Dataset version not found")
    get_dataset(db, dv.dataset_id, project_id)
    return dv


def get_experiment(db: Session, experiment_id: int, project_id: int) -> Experiment:
    return get_scoped(db, Experiment, experiment_id, project_id, "Experiment")


def get_incident(db: Session, incident_id: int, project_id: int) -> Incident:
    return get_scoped(db, Incident, incident_id, project_id, "Incident")


SORTABLE = {"created_at", "updated_at", "name", "id", "severity", "status", "type"}


def paginate(
    db: Session, stmt: Select[Any], page: int, size: int, sort: str | None, model: Any
) -> dict[str, Any]:
    if sort:
        desc = sort.startswith("-")
        field = sort.lstrip("-")
        if field in SORTABLE and hasattr(model, field):
            col = getattr(model, field)
            stmt = stmt.order_by(col.desc() if desc else col.asc())
    else:
        stmt = stmt.order_by(model.id.desc())
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    items = list(db.scalars(stmt.offset((page - 1) * size).limit(size)))
    return {"items": items, "total": total, "page": page, "size": size}
