from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select

from app.api.deps import DB, OwnedProject
from app.models import Analysis, MLModel
from app.repositories.scoped import (
    get_dataset_version,
    get_model,
    get_model_version,
    get_scoped,
    paginate,
)
from app.schemas.common import Page, PageParams
from app.schemas.operations import (
    AnalysisListItem,
    AnalysisOut,
    DriftRequest,
    PerformanceRequest,
    QualityRequest,
)
from app.services import analysis as svc
from ml_engine.drift.registry import describe_all
from ml_engine.simulation.perturbations import PERTURBATIONS

router = APIRouter(prefix="/projects/{project_id}", tags=["monitoring"])
catalog = APIRouter(prefix="/catalog", tags=["catalog"])


@catalog.get("/detectors")
def detectors() -> list[dict[str, Any]]:
    return describe_all()


@catalog.get("/perturbations")
def perturbations() -> list[dict[str, Any]]:
    return [
        {
            "name": s.name,
            "applies_to": s.applies_to,
            "label_policy": s.label_policy,
            "supports_row_severity": s.supports_row_severity,
            "description": s.description,
        }
        for s in PERTURBATIONS.values()
    ]


@router.post("/drift", response_model=AnalysisOut, status_code=status.HTTP_201_CREATED)
def run_drift(body: DriftRequest, project: OwnedProject, db: DB) -> Analysis:
    ref = get_dataset_version(db, body.reference_dataset_version_id, project.id)
    cur = get_dataset_version(db, body.current_dataset_version_id, project.id)
    model = get_model(db, body.model_id, project.id) if body.model_id else None
    return svc.run_drift(db, project, ref, cur, body.model_dump(), model)


@router.post("/data-quality", response_model=AnalysisOut, status_code=status.HTTP_201_CREATED)
def run_quality(body: QualityRequest, project: OwnedProject, db: DB) -> Analysis:
    ref = get_dataset_version(db, body.reference_dataset_version_id, project.id)
    cur = get_dataset_version(db, body.current_dataset_version_id, project.id)
    return svc.run_quality(db, project, ref, cur, body.model_dump())


@router.post("/performance", response_model=AnalysisOut, status_code=status.HTTP_201_CREATED)
def run_performance(body: PerformanceRequest, project: OwnedProject, db: DB) -> Analysis:
    mv = get_model_version(db, body.model_version_id, project.id)
    model = db.get(MLModel, mv.model_id)
    assert model is not None
    cur = get_dataset_version(db, body.current_dataset_version_id, project.id)
    ref = (
        get_dataset_version(db, body.reference_dataset_version_id, project.id)
        if body.reference_dataset_version_id
        else None
    )
    return svc.run_performance(db, project, model, mv, cur, ref, body.model_dump())


@router.get("/analyses", response_model=Page[AnalysisListItem])
def list_analyses(
    project: OwnedProject,
    db: DB,
    p: PageParams = Depends(),
    kind: str | None = Query(None, pattern="^(drift|performance|data_quality)$"),
) -> dict[str, Any]:
    stmt = select(Analysis).where(Analysis.project_id == project.id)
    if kind:
        stmt = stmt.where(Analysis.kind == kind)
    return paginate(db, stmt, p.page, p.size, p.sort, Analysis)


@router.get("/analyses/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: int, project: OwnedProject, db: DB) -> Analysis:
    return get_scoped(db, Analysis, analysis_id, project.id, "Analysis")


@router.get("/drift/history")
def drift_history(
    project: OwnedProject,
    db: DB,
    feature: str = Query(..., max_length=200),
    detector: str = Query("psi", max_length=60),
) -> list[dict[str, Any]]:
    from app.models import DriftResultRecord

    rows = db.execute(
        select(
            Analysis.id,
            Analysis.created_at,
            DriftResultRecord.statistic,
            DriftResultRecord.p_value,
            DriftResultRecord.drift_detected,
        )
        .join(DriftResultRecord, DriftResultRecord.analysis_id == Analysis.id)
        .where(
            Analysis.project_id == project.id,
            DriftResultRecord.feature == feature,
            DriftResultRecord.detector == detector,
        )
        .order_by(Analysis.created_at)
    ).all()
    return [
        {
            "analysis_id": r[0],
            "created_at": r[1],
            "statistic": r[2],
            "p_value": r[3],
            "drift_detected": r[4],
        }
        for r in rows
    ]
