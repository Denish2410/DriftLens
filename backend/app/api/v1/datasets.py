from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy import select

from app.api.deps import DB, CurrentUser, OwnedProject
from app.core.config import get_settings
from app.core.errors import ConflictError, ValidationFailed
from app.models import Dataset, DatasetVersion
from app.repositories.scoped import get_dataset, get_dataset_version, paginate
from app.schemas.common import Page, PageParams
from app.schemas.resources import DatasetIn, DatasetOut, DatasetVersionOut
from app.services import audit, storage
from app.services import datasets as ds
from ml_engine.datasets.synthetic import DEMOS

router = APIRouter(prefix="/projects/{project_id}/datasets", tags=["datasets"])


@router.get("", response_model=Page[DatasetOut])
def list_datasets(
    project: OwnedProject,
    db: DB,
    p: PageParams = Depends(),
    role: str | None = Query(None, pattern="^(reference|current|training)$"),
) -> dict[str, Any]:
    stmt = select(Dataset).where(Dataset.project_id == project.id)
    if role:
        stmt = stmt.where(Dataset.role == role)
    return paginate(db, stmt, p.page, p.size, p.sort, Dataset)


@router.post("", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def create_dataset(body: DatasetIn, project: OwnedProject, user: CurrentUser, db: DB) -> Dataset:
    if db.scalar(
        select(Dataset.id).where(Dataset.project_id == project.id, Dataset.name == body.name)
    ):
        raise ConflictError("A dataset with this name already exists")
    d = Dataset(project_id=project.id, **body.model_dump())
    db.add(d)
    db.flush()
    audit.record(db, "dataset.create", "dataset", d.id, user_id=user.id, project_id=project.id)
    return d


@router.post(
    "/{dataset_id}/versions", response_model=DatasetVersionOut, status_code=status.HTTP_201_CREATED
)
def upload_version(
    dataset_id: int,
    project: OwnedProject,
    user: CurrentUser,
    db: DB,
    file: UploadFile = File(...),
    target_column: str | None = Form(None, max_length=200),
    prediction_column: str | None = Form(None, max_length=200),
    probability_column: str | None = Form(None, max_length=200),
    timestamp_column: str | None = Form(None, max_length=200),
    excluded_columns: str = Form("", max_length=5000),
) -> DatasetVersion:
    dataset = get_dataset(db, dataset_id, project.id)
    fmt = storage.detect_format(file.filename or "")
    data = storage.read_limited(file.file, get_settings().max_upload_bytes)
    roles = {
        "target_column": target_column or None,
        "prediction_column": prediction_column or None,
        "probability_column": probability_column or None,
        "timestamp_column": timestamp_column or None,
        "excluded_columns": [c.strip() for c in excluded_columns.split(",") if c.strip()],
    }
    dv = ds.create_version(db, dataset, data, file.filename or "", fmt, roles)
    audit.record(
        db,
        "dataset_version.upload",
        "dataset_version",
        dv.id,
        user_id=user.id,
        project_id=project.id,
        details={"sha256": dv.sha256, "rows": dv.row_count},
    )
    return dv


@router.post("/demo", response_model=DatasetVersionOut, status_code=status.HTTP_201_CREATED)
def create_demo(
    project: OwnedProject,
    user: CurrentUser,
    db: DB,
    demo: Literal["customer_churn", "house_prices", "fraud_detection"] = Query(...),
    rows: int = Query(5000, ge=500, le=50000),
    seed: int = Query(0, ge=0),
    name: str | None = Query(None, max_length=120),
) -> DatasetVersion:
    """Generate a clearly labelled synthetic demo dataset (no personal data)."""
    synth = DEMOS[demo](n=rows, seed=seed)
    ds_name = name or f"demo-{demo}-seed{seed}"
    if db.scalar(
        select(Dataset.id).where(Dataset.project_id == project.id, Dataset.name == ds_name)
    ):
        raise ConflictError("A dataset with this name already exists")
    dataset = Dataset(
        project_id=project.id,
        name=ds_name,
        role="reference",
        description=f"DEMO DATA - synthetic: {synth.description}",
    )
    db.add(dataset)
    db.flush()
    dv = ds.create_version_from_frame(
        db,
        dataset,
        synth.frame,
        f"{demo}.csv",
        {"target_column": synth.target, "excluded_columns": []},
        "demo",
        {"demo": demo, "seed": seed, "rows": rows, "synthetic": True},
    )
    audit.record(
        db, "dataset.demo", "dataset_version", dv.id, user_id=user.id, project_id=project.id
    )
    return dv


@router.get("/versions/all")
def all_versions(project: OwnedProject, db: DB) -> list[dict[str, Any]]:
    """Every dataset version in the project (newest first) for selectors."""
    rows = db.execute(
        select(DatasetVersion, Dataset.name, Dataset.role)
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(Dataset.project_id == project.id)
        .order_by(DatasetVersion.id.desc())
        .limit(500)
    ).all()
    return [
        {
            "id": dv.id,
            "dataset_id": dv.dataset_id,
            "dataset_name": name,
            "role": role,
            "version": dv.version,
            "row_count": dv.row_count,
            "source": dv.source,
            "target_column": dv.target_column,
            "columns": list(dv.schema),
            "label": f"{name} v{dv.version} ({dv.row_count} rows)",
        }
        for dv, name, role in rows
    ]


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_one(dataset_id: int, project: OwnedProject, db: DB) -> Dataset:
    return get_dataset(db, dataset_id, project.id)


@router.get("/{dataset_id}/versions", response_model=list[DatasetVersionOut])
def list_versions(dataset_id: int, project: OwnedProject, db: DB) -> list[DatasetVersion]:
    get_dataset(db, dataset_id, project.id)
    return list(
        db.scalars(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset_id)
            .order_by(DatasetVersion.version.desc())
        )
    )


@router.get("/versions/{version_id}/profile")
def profile(version_id: int, project: OwnedProject, db: DB) -> dict[str, Any]:
    dv = get_dataset_version(db, version_id, project.id)
    return {
        "schema": dv.schema,
        "profile": dv.profile,
        "roles": {
            "target_column": dv.target_column,
            "prediction_column": dv.prediction_column,
            "probability_column": dv.probability_column,
            "timestamp_column": dv.timestamp_column,
            "excluded_columns": dv.excluded_columns,
        },
        "features": ds.feature_columns(dv),
    }


@router.get("/versions/{version_id}/preview")
def preview(
    version_id: int, project: OwnedProject, db: DB, rows: int = Query(50, ge=1, le=500)
) -> dict[str, Any]:
    return ds.preview(get_dataset_version(db, version_id, project.id), rows)


@router.get("/versions/{version_id}/schema-diff")
def schema_diff(
    version_id: int,
    project: OwnedProject,
    db: DB,
    against: int = Query(..., description="reference dataset version id"),
) -> dict[str, Any]:
    cur = get_dataset_version(db, version_id, project.id)
    ref = get_dataset_version(db, against, project.id)
    if ref.id == cur.id:
        raise ValidationFailed("choose two different versions")
    return ds.schema_diff(ref, cur)
