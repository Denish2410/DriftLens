"""Calibration profiles and label-free accuracy estimates (binary classifiers)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select

from app.api.deps import DB, CurrentUser, OwnedProject
from app.core.errors import ValidationFailed
from app.models import CalibrationProfile, MLModel, PerformanceEstimate
from app.repositories.scoped import get_dataset_version, get_model_version, get_scoped, paginate
from app.schemas.common import Page, PageParams
from app.schemas.estimation import (
    CalibrationProfileOut,
    CalibrationProfileRequest,
    EstimateOut,
    EstimateRequest,
)
from app.services import estimation as svc

router = APIRouter(prefix="/projects/{project_id}", tags=["performance estimation"])


@router.post(
    "/calibration-profiles",
    response_model=CalibrationProfileOut,
    status_code=status.HTTP_201_CREATED,
)
def create_profile(
    body: CalibrationProfileRequest, project: OwnedProject, user: CurrentUser, db: DB
) -> CalibrationProfile:
    """Fit a calibrator on one part of held-out labelled reference data and validate it on
    the other. Unsuitable data yields a stored profile with status 'unavailable'."""
    mv = get_model_version(db, body.model_version_id, project.id)
    model = db.get(MLModel, mv.model_id)
    assert model is not None
    dv = get_dataset_version(db, body.dataset_version_id, project.id)
    return svc.create_profile(db, project, user.id, mv, model, dv, body.model_dump())


@router.get("/calibration-profiles", response_model=Page[CalibrationProfileOut])
def list_profiles(
    project: OwnedProject,
    db: DB,
    p: PageParams = Depends(),
    model_version_id: int | None = Query(None),
) -> dict[str, Any]:
    stmt = select(CalibrationProfile).where(CalibrationProfile.project_id == project.id)
    if model_version_id:
        stmt = stmt.where(CalibrationProfile.model_version_id == model_version_id)
    return paginate(db, stmt, p.page, p.size, p.sort, CalibrationProfile)


@router.get("/calibration-profiles/{profile_id}", response_model=CalibrationProfileOut)
def get_profile(profile_id: int, project: OwnedProject, db: DB) -> CalibrationProfile:
    return get_scoped(db, CalibrationProfile, profile_id, project.id, "Calibration profile")


@router.post(
    "/performance-estimates", response_model=EstimateOut, status_code=status.HTTP_201_CREATED
)
def create_estimate(
    body: EstimateRequest, project: OwnedProject, user: CurrentUser, db: DB
) -> PerformanceEstimate:
    """Estimate accuracy without labels. The result's ``kind`` is always 'estimated' or
    'unavailable' - never 'measured'. Measured accuracy on any labelled rows in the same
    batch is returned separately for comparison."""
    mv = get_model_version(db, body.model_version_id, project.id)
    model = db.get(MLModel, mv.model_id)
    assert model is not None
    prof = None
    if body.calibration_profile_id:
        prof = get_scoped(
            db, CalibrationProfile, body.calibration_profile_id, project.id, "Calibration profile"
        )
        if prof.model_version_id != mv.id:
            raise ValidationFailed("calibration profile belongs to another model version")
        if prof.status != "ok":
            prof = None  # recorded as unavailable below, with the reason
    else:
        prof = svc.latest_profile(db, project.id, mv.id)
    dv = (
        get_dataset_version(db, body.dataset_version_id, project.id)
        if body.dataset_version_id
        else None
    )
    return svc.create_estimate(db, project, user.id, mv, model, prof, body.model_dump(), dv)


@router.get("/performance-estimates", response_model=Page[EstimateOut])
def list_estimates(
    project: OwnedProject,
    db: DB,
    p: PageParams = Depends(),
    model_version_id: int | None = Query(None),
) -> dict[str, Any]:
    stmt = select(PerformanceEstimate).where(PerformanceEstimate.project_id == project.id)
    if model_version_id:
        stmt = stmt.where(PerformanceEstimate.model_version_id == model_version_id)
    return paginate(db, stmt, p.page, p.size, p.sort or "-id", PerformanceEstimate)


@router.get("/performance-estimates/{estimate_id}", response_model=EstimateOut)
def get_estimate(estimate_id: int, project: OwnedProject, db: DB) -> PerformanceEstimate:
    return get_scoped(db, PerformanceEstimate, estimate_id, project.id, "Performance estimate")
