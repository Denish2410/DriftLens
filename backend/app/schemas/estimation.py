"""Schemas for calibration profiles and label-free performance estimates."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.common import ORM


class CalibrationProfileRequest(BaseModel):
    model_version_id: int
    dataset_version_id: int = Field(
        description="Labelled reference data the model did not "
        "train on (held-out split used automatically "
        "when it is the training dataset)"
    )
    method: Literal["auto", "platt", "isotonic", "none"] = "auto"
    threshold: float = Field(0.5, gt=0, lt=1)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    validation_fraction: float = Field(0.5, ge=0.2, le=0.8)
    positive_label: Any | None = Field(
        None, description="Required for metadata-only versions whose labels are not 0/1"
    )


class CalibrationProfileOut(ORM):
    id: int
    model_version_id: int
    dataset_version_id: int | None
    status: str
    method: str
    quality: str | None
    threshold: float
    seed: int
    positive_label: Any
    reference_rows: int
    leakage_guard: dict[str, Any]
    profile: dict[str, Any]
    reportable: bool
    non_reportable_reason: str | None
    created_at: datetime


class EstimateRequest(BaseModel):
    model_version_id: int
    calibration_profile_id: int | None = None
    source: Literal["dataset_version", "ingested"] = "dataset_version"
    dataset_version_id: int | None = None
    window_start: datetime | None = None
    window_end: datetime | None = None
    threshold: float | None = Field(None, gt=0, lt=1)
    non_reportable: bool = Field(
        False,
        description="Mark as test/demo output that must not be reported as production performance",
    )

    @model_validator(mode="after")
    def _source_fields(self) -> EstimateRequest:
        if self.source == "dataset_version" and self.dataset_version_id is None:
            raise ValueError("dataset_version_id is required for source 'dataset_version'")
        if self.window_start and self.window_end and self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        return self


class EstimateOut(ORM):
    id: int
    model_version_id: int
    calibration_profile_id: int | None
    source: str
    dataset_version_id: int | None
    window_start: datetime | None
    window_end: datetime | None
    metric: str
    kind: str
    value: float | None
    interval_low: float | None
    interval_high: float | None
    threshold: float
    sample_size: int
    measured_value: float | None
    measured_rows: int
    result: dict[str, Any]
    reportable: bool
    non_reportable_reason: str | None
    created_at: datetime
