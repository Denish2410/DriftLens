"""Calibration profiles and label-free performance estimates with provenance."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, TimestampMixin


class CalibrationProfile(TimestampMixin, Base):
    """Calibrator fitted and validated on disjoint held-out labelled reference rows."""

    __tablename__ = "calibration_profiles"
    __table_args__ = (
        Index("ix_calibration_profiles_project_mv", "project_id", "model_version_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE")
    )
    dataset_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    status: Mapped[str] = mapped_column(String(20))  # ok | unavailable
    method: Mapped[str] = mapped_column(String(20))
    quality: Mapped[str | None] = mapped_column(String(20))
    threshold: Mapped[float] = mapped_column(Float)
    seed: Mapped[int] = mapped_column(Integer)
    positive_label: Mapped[Any] = mapped_column(JSON)
    reference_rows: Mapped[int] = mapped_column(Integer, default=0)
    # How leakage was prevented, e.g. held-out split of the training data.
    leakage_guard: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    profile: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    reportable: Mapped[bool] = mapped_column(Boolean, default=True)
    non_reportable_reason: Mapped[str | None] = mapped_column(String(300))


class PerformanceEstimate(Base):
    """One estimate (or an explicit 'unavailable' result) for a batch of predictions."""

    __tablename__ = "performance_estimates"
    __table_args__ = (
        Index("ix_performance_estimates_mv_created", "model_version_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE")
    )
    calibration_profile_id: Mapped[int | None] = mapped_column(
        ForeignKey("calibration_profiles.id", ondelete="SET NULL")
    )
    source: Mapped[str] = mapped_column(String(20))  # dataset_version | ingested
    dataset_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    metric: Mapped[str] = mapped_column(String(30), default="accuracy")
    kind: Mapped[str] = mapped_column(String(20))  # estimated | unavailable
    value: Mapped[float | None] = mapped_column(Float)
    interval_low: Mapped[float | None] = mapped_column(Float)
    interval_high: Mapped[float | None] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    sample_size: Mapped[int] = mapped_column(Integer, default=0)
    # Measured accuracy on whatever labelled rows the same batch already has (for comparison).
    measured_value: Mapped[float | None] = mapped_column(Float)
    measured_rows: Mapped[int] = mapped_column(Integer, default=0)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    reportable: Mapped[bool] = mapped_column(Boolean, default=True)
    non_reportable_reason: Mapped[str | None] = mapped_column(String(300))
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
