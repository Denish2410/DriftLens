"""Schemas for analyses, experiments, incidents, ingestion and reports."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.common import ORM


class DriftRequest(BaseModel):
    reference_dataset_version_id: int
    current_dataset_version_id: int
    features: list[str] | None = Field(None, max_length=500)
    numerical_detectors: list[str] = Field(
        default_factory=lambda: ["ks_test", "psi", "wasserstein"]
    )
    categorical_detectors: list[str] = Field(
        default_factory=lambda: ["chi_square", "total_variation", "unseen_categories"]
    )
    multivariate_detectors: list[str] = Field(default_factory=lambda: ["pca_reconstruction"])
    thresholds: dict[str, float] = Field(default_factory=dict)
    correction: Literal["none", "bonferroni", "benjamini_hochberg"] = "benjamini_hochberg"
    vote: Literal["any", "majority", "all"] = "majority"
    model_id: int | None = None


class QualityRequest(BaseModel):
    reference_dataset_version_id: int
    current_dataset_version_id: int
    max_missing_increase: float = Field(0.05, ge=0, le=1)
    max_outlier_rate: float = Field(0.01, ge=0, le=1)
    max_age_hours: float | None = Field(None, gt=0)


class PerformanceRequest(BaseModel):
    model_version_id: int
    current_dataset_version_id: int
    reference_dataset_version_id: int | None = None
    window: str | None = Field(None, pattern=r"^\d+[hDW]$")
    subgroup_column: str | None = None
    degradation_tolerance: dict[str, float] = Field(
        default_factory=lambda: {"f1": 0.05, "rmse": 0.1}
    )


class AnalysisOut(ORM):
    id: int
    project_id: int
    kind: str
    model_version_id: int | None
    reference_dataset_version_id: int | None
    current_dataset_version_id: int | None
    config: dict[str, Any]
    summary: dict[str, Any]
    result: dict[str, Any]
    duration_ms: float
    created_at: datetime


class AnalysisListItem(ORM):
    id: int
    kind: str
    summary: dict[str, Any]
    created_at: datetime


class ScenarioIn(BaseModel):
    perturbation: str = Field(max_length=60)
    features: list[str] = Field(default_factory=list, max_length=20)
    params: dict[str, Any] = Field(default_factory=dict)
    label: str | None = Field(None, max_length=120)


class StressTestRequest(BaseModel):
    model_version_id: int
    dataset_version_id: int
    scenarios: list[ScenarioIn] = Field(min_length=1, max_length=20)
    severities: list[float] = Field(min_length=1, max_length=21)
    metric: str = Field(max_length=40)
    min_acceptable: float
    trials: int = Field(3, ge=1, le=20)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    name: str = Field("", max_length=200)


class SimulationRequest(BaseModel):
    dataset_version_id: int
    perturbation: str = Field(max_length=60)
    features: list[str] = Field(default_factory=list, max_length=50)
    severity: float = Field(ge=0, le=1)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    pattern: Literal["sudden", "gradual", "incremental", "recurring"] = "sudden"
    start: int = Field(0, ge=0)
    duration: int = Field(0, ge=0)
    period: int = Field(0, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)
    name: str = Field(min_length=1, max_length=120, pattern=r"^[\w .\-]+$")


class BenchmarkScenarioIn(BaseModel):
    name: str = Field(max_length=80)
    pattern: Literal["sudden", "gradual", "none"] = "sudden"
    severity: float = Field(1.0, ge=0, le=10)
    length: int = Field(3000, ge=400, le=50000)
    drift_start: int = Field(1500, ge=0)
    duration: int = Field(500, ge=1)


class BenchmarkRequest(BaseModel):
    detectors: list[str] = Field(min_length=1, max_length=15)
    scenarios: list[BenchmarkScenarioIn] = Field(min_length=1, max_length=10)
    eval_seeds: list[int] = Field(min_length=1, max_length=50)
    tuning_seeds: list[int] = Field(default_factory=list, max_length=50)
    window: int = Field(200, ge=20, le=5000)
    calibrate: bool = False
    target_false_alarm: float = Field(0.05, gt=0, lt=1)
    name: str = Field("", max_length=200)


class ForecastRequest(BaseModel):
    model_id: int | None = None
    feature: str | None = Field(None, max_length=200)
    detector: str = Field("psi", max_length=60)
    values: list[float] | None = Field(None, max_length=5000)
    horizon: int = Field(7, ge=1, le=60)
    threshold: float | None = None


class TrainingRequest(BaseModel):
    model_id: int
    dataset_version_id: int
    algorithm: Literal[
        "logistic_regression", "random_forest", "gradient_boosting", "xgboost", "ridge"
    ] = "random_forest"
    features: list[str] = Field(min_length=1, max_length=500)
    categorical_features: list[str] = Field(default_factory=list)
    target_column: str = Field(max_length=200)
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    test_size: float = Field(0.25, gt=0.05, lt=0.6)
    timestamp_column: str | None = None
    version: str = Field(min_length=1, max_length=40, pattern=r"^[\w.\-]+$")
    compare_with_version_id: int | None = None

    @model_validator(mode="after")
    def _no_leak(self) -> TrainingRequest:
        if self.target_column in self.features:
            raise ValueError("target column cannot be a feature")
        return self


class ExplainRequest(BaseModel):
    model_version_id: int
    dataset_version_id: int
    current_dataset_version_id: int | None = None
    max_rows: int = Field(200, ge=10, le=1000)
    seed: int = Field(0, ge=0)


class ExperimentOut(ORM):
    id: int
    project_id: int
    type: str
    name: str
    status: str
    progress: float
    config: dict[str, Any]
    seed: int
    model_version_id: int | None
    dataset_version_id: int | None
    summary: dict[str, Any]
    error: str | None
    attempts: int
    environment: dict[str, Any]
    started_at: datetime | None
    finished_at: datetime | None
    duration_ms: float | None
    created_at: datetime


class IncidentOut(ORM):
    id: int
    project_id: int
    model_id: int | None
    type: str
    severity: str
    status: str
    title: str
    evidence: dict[str, Any]
    occurrences: int
    first_seen_at: datetime
    last_seen_at: datetime
    acknowledged_at: datetime | None
    resolved_at: datetime | None


class IncidentEventOut(ORM):
    id: int
    actor_id: int | None
    event_type: str
    from_status: str | None
    to_status: str | None
    note: str
    created_at: datetime


class IncidentTransition(BaseModel):
    status: Literal["open", "acknowledged", "investigating", "resolved"]
    note: str = Field("", max_length=5000)


class IncidentNote(BaseModel):
    note: str = Field(min_length=1, max_length=5000)


class RecommendationOut(ORM):
    id: int
    model_id: int | None
    type: str
    severity: str
    title: str
    payload: dict[str, Any]
    status: str
    created_at: datetime


class PredictionIn(BaseModel):
    model_version_id: int
    prediction_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime
    features: dict[str, Any] = Field(default_factory=dict)
    prediction: Any
    probabilities: Any | None = None
    latency_ms: float | None = Field(None, ge=0)
    actual: Any | None = None


class PredictionBatch(BaseModel):
    events: list[PredictionIn] = Field(min_length=1, max_length=1000)


class LabelIn(BaseModel):
    model_version_id: int
    prediction_id: str = Field(min_length=1, max_length=128)
    label: Any


class LabelBatch(BaseModel):
    labels: list[LabelIn] = Field(min_length=1, max_length=5000)


class ReportRequest(BaseModel):
    report_type: Literal[
        "model_health",
        "drift",
        "performance",
        "data_quality",
        "stress_test",
        "vulnerability",
        "benchmark",
        "retraining",
        "incident_history",
    ]
    analysis_id: int | None = None
    experiment_id: int | None = None
    model_id: int | None = None
    title: str = Field("", max_length=300)


class ReportOut(ORM):
    id: int
    report_type: str
    title: str
    source: dict[str, Any]
    content: dict[str, Any]
    created_at: datetime
