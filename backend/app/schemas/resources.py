"""Schemas for projects, model registry and datasets."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.common import ORM

Task = Literal["binary_classification", "multiclass_classification", "regression"]
NAME = Field(min_length=1, max_length=120, pattern=r"^[\w .\-]+$")


class ProjectIn(BaseModel):
    name: str = NAME
    description: str = Field("", max_length=2000)


class ProjectUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120, pattern=r"^[\w .\-]+$")
    description: str | None = Field(None, max_length=2000)
    alert_settings: dict[str, Any] | None = None


class ProjectOut(ORM):
    id: int
    name: str
    description: str
    alert_settings: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class ApiKeyOut(ORM):
    id: int
    name: str
    prefix: str
    created_at: datetime
    revoked_at: datetime | None
    last_used_at: datetime | None


class ApiKeyCreated(ApiKeyOut):
    key: str  # shown exactly once


class ModelIn(BaseModel):
    name: str = NAME
    description: str = Field("", max_length=2000)
    model_type: str = Field("external", max_length=60)
    task: Task
    evaluation_metrics: list[str] = Field(default_factory=list, max_length=20)
    thresholds: dict[str, float] = Field(default_factory=dict)


class ModelUpdate(BaseModel):
    description: str | None = Field(None, max_length=2000)
    evaluation_metrics: list[str] | None = Field(None, max_length=20)
    thresholds: dict[str, float] | None = None
    status: Literal["active", "archived"] | None = None


class ModelOut(ORM):
    id: int
    project_id: int
    name: str
    description: str
    model_type: str
    task: str
    status: str
    evaluation_metrics: list[str]
    thresholds: dict[str, Any]
    active_version_id: int | None
    created_at: datetime
    updated_at: datetime


class MetadataVersionIn(BaseModel):
    """Register an externally hosted model for metadata-only monitoring."""

    version: str = Field(min_length=1, max_length=40, pattern=r"^[\w.\-]+$")
    features: list[str] = Field(min_length=1, max_length=500)
    categorical_features: list[str] = Field(default_factory=list)
    target_column: str | None = Field(None, max_length=200)
    reference_dataset_version_id: int | None = None
    notes: str = Field("", max_length=2000)


class ModelVersionOut(ORM):
    id: int
    model_id: int
    version: str
    source: str
    features: list[str]
    categorical_features: list[str]
    target_column: str | None
    artifact_sha256: str | None
    training_config: dict[str, Any]
    metrics: dict[str, Any]
    environment: dict[str, Any]
    reference_dataset_version_id: int | None
    parent_version_id: int | None
    notes: str
    created_at: datetime


class DatasetIn(BaseModel):
    name: str = NAME
    role: Literal["reference", "current", "training"] = "reference"
    description: str = Field("", max_length=2000)


class DatasetOut(ORM):
    id: int
    project_id: int
    name: str
    role: str
    description: str
    created_at: datetime


class DatasetVersionOut(ORM):
    id: int
    dataset_id: int
    version: int
    original_filename: str
    file_format: str
    sha256: str
    size_bytes: int
    row_count: int
    column_count: int
    schema_: dict[str, Any] = Field(alias="schema")
    target_column: str | None
    prediction_column: str | None
    probability_column: str | None
    timestamp_column: str | None
    excluded_columns: list[str]
    source: str
    lineage: dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True, "populate_by_name": True}


class ColumnRoles(BaseModel):
    target_column: str | None = None
    prediction_column: str | None = None
    probability_column: str | None = None
    timestamp_column: str | None = None
    excluded_columns: list[str] = Field(default_factory=list)
