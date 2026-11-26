"""Persistent experiments (background jobs) and their normalised results."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, TimestampMixin

EXPERIMENT_TYPES = (
    "drift_analysis",
    "performance_evaluation",
    "stress_test",
    "benchmark",
    "forecast",
    "training",
    "explainability",
    "simulation",
)
TERMINAL = ("completed", "failed", "cancelled")


class Experiment(TimestampMixin, Base):
    __tablename__ = "experiments"
    __table_args__ = (Index("ix_experiments_project_status", "project_id", "status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(30))
    name: Mapped[str] = mapped_column(String(200), default="")
    status: Mapped[str] = mapped_column(String(20), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    seed: Mapped[int] = mapped_column(BigInteger, default=0)
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    dataset_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    artifact_key: Mapped[str | None] = mapped_column(String(300))
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=1)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    environment: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[float | None] = mapped_column(Float)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))


class StressTrialRecord(Base):
    __tablename__ = "stress_test_results"
    __table_args__ = (
        Index("ix_stress_test_results_exp_cell", "experiment_id", "scenario", "severity"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"))
    scenario: Mapped[str] = mapped_column(String(200))
    perturbation: Mapped[str] = mapped_column(String(60))
    severity: Mapped[float] = mapped_column(Float)
    trial: Mapped[int] = mapped_column(Integer)
    seed: Mapped[int] = mapped_column(BigInteger)  # unsigned 32-bit seeds exceed INTEGER
    metric: Mapped[str] = mapped_column(String(40))
    metric_value: Mapped[float | None] = mapped_column(Float)
    labels_source: Mapped[str] = mapped_column(String(20))
    prediction_shift: Mapped[float | None] = mapped_column(Float)
    latency_ms_per_row: Mapped[float] = mapped_column(Float)
    error: Mapped[str | None] = mapped_column(Text)


class VulnerabilityFinding(Base):
    __tablename__ = "vulnerability_findings"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    scenario: Mapped[str] = mapped_column(String(200))
    features: Mapped[list[str]] = mapped_column(JSON, default=list)
    loss_auc: Mapped[float | None] = mapped_column(Float)
    worst_severity: Mapped[float | None] = mapped_column(Float)
    worst_loss: Mapped[float | None] = mapped_column(Float)
    boundary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    rank: Mapped[int] = mapped_column(Integer)
