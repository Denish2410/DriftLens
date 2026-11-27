"""Calibration profiles and label-free accuracy estimates for binary classifiers.

Leakage safety: a profile is fitted on labelled reference data the model did not
train on. When the reference dataset *is* the model's training dataset (same
SHA-256), only the deterministic held-out split recorded at training time is used.

Reportability: estimates computed from synthetic data (demo or simulation
datasets) are stored with ``reportable = False`` and a reason, as are estimates
the caller marks as test output. They are never presented as production results.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailed
from app.models import (
    CalibrationProfile,
    DatasetVersion,
    MLModel,
    ModelVersion,
    PerformanceEstimate,
    Project,
)
from app.services import audit
from app.services import datasets as ds
from app.services.datasets import _jsonable
from app.services.ingestion import joined_frame
from app.services.registry import StoredPipelineAdapter
from ml_engine.models.training import TrainingConfig, split_frame
from ml_engine.performance.calibration import build_calibration_profile
from ml_engine.performance.estimation import (
    ClassOrderError,
    estimate_accuracy,
    unavailable,
    validate_class_order,
)

SYNTHETIC_SOURCES = {"demo", "simulation"}


def _require_binary(model: MLModel) -> None:
    if model.task != "binary_classification":
        raise ValidationFailed(
            f"Label-free estimation supports binary classifiers only; this "
            f"model's task is {model.task}."
        )


def _synthetic_reason(dv: DatasetVersion | None) -> str | None:
    if dv is not None and dv.source in SYNTHETIC_SOURCES:
        return f"computed from {dv.source} (synthetic) data; not production evidence"
    return None


def _class_order(
    mv: ModelVersion, positive_label: Any, labels: pd.Series | None
) -> tuple[list[Any], Any]:
    if mv.source == "internal":
        classes = mv.training_config.get("classes")
        pos = mv.training_config.get("positive_label", 1)
    else:
        observed = (
            sorted(pd.Series(labels).dropna().unique().tolist()) if labels is not None else []
        )
        classes = observed
        pos = positive_label if positive_label is not None else 1
    try:
        validate_class_order(classes, pos)
    except ClassOrderError as exc:
        raise ValidationFailed(str(exc)) from exc
    return classes, pos


def _scores(
    mv: ModelVersion, model: MLModel, dv: DatasetVersion, frame: pd.DataFrame
) -> np.ndarray:
    """P(positive) for every row: real inference for internal versions, the supplied
    probability column for metadata-only versions."""
    if mv.source == "internal":
        proba = StoredPipelineAdapter(mv, model.task).predict_proba(frame)
        return np.asarray(proba, dtype=float)
    if not dv.probability_column:
        raise ValidationFailed(
            "Metadata-only versions need a dataset with a probability column holding P(positive)."
        )
    return pd.to_numeric(frame[dv.probability_column], errors="coerce").to_numpy(float)


def _reference_rows(
    mv: ModelVersion, dv: DatasetVersion, frame: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = mv.training_config
    if mv.source == "internal" and cfg.get("dataset_sha256") == dv.sha256:
        tc = TrainingConfig(
            task="binary_classification",
            target=cfg["target_column"],
            features=cfg["features"],
            seed=int(cfg.get("seed", 0)),
            test_size=float(cfg.get("test_size", 0.25)),
            timestamp_column=cfg.get("timestamp_column"),
        )
        _, held_out = split_frame(frame, tc)
        if len(held_out) != cfg.get("test_rows", len(held_out)):
            raise ValidationFailed(
                "Could not reproduce the training hold-out split; refusing "
                "to calibrate on possibly seen rows."
            )
        return held_out, {
            "strategy": "training_holdout_split",
            "detail": "reference dataset is the training dataset; only the "
            "deterministic held-out split from training is used",
            "rows": len(held_out),
        }
    labelled = frame[frame[target].notna()]
    strategy = "independent_dataset" if mv.source == "internal" else "external_predictions"
    return labelled, {
        "strategy": strategy,
        "detail": "reference dataset differs from the training dataset"
        if mv.source == "internal"
        else "probabilities supplied by the external model in the dataset",
        "rows": len(labelled),
    }


def create_profile(
    db: Session,
    project: Project,
    user_id: int,
    mv: ModelVersion,
    model: MLModel,
    dv: DatasetVersion,
    req: dict[str, Any],
) -> CalibrationProfile:
    _require_binary(model)
    target = dv.target_column or mv.target_column
    frame = ds.load(dv)
    if not target or target not in frame.columns:
        raise ValidationFailed("Reference dataset needs the ground-truth target column.")
    rows, guard = _reference_rows(mv, dv, frame, target)
    classes, pos = _class_order(mv, req.get("positive_label"), rows[target])
    scores = _scores(mv, model, dv, rows)
    y = (rows[target].to_numpy() == pos).astype(int)
    result = build_calibration_profile(
        scores,
        y,
        method=req["method"],
        threshold=req["threshold"],
        seed=req["seed"],
        validation_fraction=req["validation_fraction"],
    )
    result = _jsonable({**result, "classes": classes})
    if result.get("status") == "ok" and set(np.unique(rows[target].dropna())) - set(classes):
        result["warnings"].append("Reference labels contain values outside the class ordering.")
    reason = _synthetic_reason(dv)
    prof = CalibrationProfile(
        project_id=project.id,
        model_version_id=mv.id,
        dataset_version_id=dv.id,
        created_by=user_id,
        status=result.get("status", "unavailable"),
        method=result.get("calibrator", {}).get("method", req["method"]),
        quality=result.get("quality"),
        threshold=req["threshold"],
        seed=req["seed"],
        positive_label=_jsonable(pos),
        reference_rows=len(rows),
        leakage_guard=guard,
        profile=result,
        reportable=reason is None,
        non_reportable_reason=reason,
    )
    db.add(prof)
    db.flush()
    audit.record(
        db,
        "calibration_profile.create",
        "calibration_profile",
        prof.id,
        user_id=user_id,
        project_id=project.id,
        details={"model_version_id": mv.id, "dataset_version_id": dv.id, "status": prof.status},
    )
    return prof


def latest_profile(db: Session, project_id: int, mv_id: int) -> CalibrationProfile | None:
    return db.scalar(
        select(CalibrationProfile)
        .where(
            CalibrationProfile.project_id == project_id,
            CalibrationProfile.model_version_id == mv_id,
            CalibrationProfile.status == "ok",
        )
        .order_by(CalibrationProfile.id.desc())
    )


def _measured(
    scores: np.ndarray, labels: pd.Series, pos: Any, threshold: float
) -> tuple[float | None, int]:
    mask = labels.notna().to_numpy() & np.isfinite(scores)
    if not mask.any():
        return None, 0
    pred = scores[mask] >= threshold
    truth = labels.to_numpy()[mask] == pos
    return float(np.mean(pred == truth)), int(mask.sum())


def create_estimate(
    db: Session,
    project: Project,
    user_id: int,
    mv: ModelVersion,
    model: MLModel,
    prof: CalibrationProfile | None,
    req: dict[str, Any],
    dv: DatasetVersion | None,
) -> PerformanceEstimate:
    _require_binary(model)
    threshold = req.get("threshold") or (prof.threshold if prof else 0.5)
    pos = prof.positive_label if prof else mv.training_config.get("positive_label", 1)
    measured: tuple[float | None, int] = (None, 0)
    window: tuple[datetime | None, datetime | None] = (
        req.get("window_start"),
        req.get("window_end"),
    )
    if req["source"] == "dataset_version":
        assert dv is not None
        frame = ds.load(dv)
        scores = _scores(mv, model, dv, frame)
        target = dv.target_column or mv.target_column
        if target and target in frame.columns:
            measured = _measured(scores, frame[target], pos, threshold)
    else:
        events = joined_frame(db, mv.id)
        if not events.empty:
            ts = pd.to_datetime(events["_timestamp"], utc=True)
            keep = np.ones(len(events), bool)
            if window[0]:
                keep &= (ts >= pd.Timestamp(window[0])).to_numpy()
            if window[1]:
                keep &= (ts < pd.Timestamp(window[1])).to_numpy()
            events = events[keep]
        if events.empty:
            scores = np.array([])
        else:
            numeric = events["_probability"].map(
                lambda v: isinstance(v, int | float) and not isinstance(v, bool)
            )
            scores = np.where(
                numeric, pd.to_numeric(events["_probability"], errors="coerce"), np.nan
            ).astype(float)
            measured = _measured(scores, events["_actual"], pos, threshold)

    if prof is None:
        result = unavailable(
            "no calibration profile for this model version: fit one on "
            "held-out labelled reference data first",
            n=len(scores),
        )
    else:
        result = estimate_accuracy(scores, prof.profile, threshold=threshold)
    result = _jsonable(result)
    reasons = [
        r
        for r in (
            _synthetic_reason(dv),
            "explicitly marked as test output" if req.get("non_reportable") else None,
            prof.non_reportable_reason if prof and not prof.reportable else None,
        )
        if r
    ]
    reasons = list(dict.fromkeys(reasons))  # dataset and profile may share a reason
    interval = result.get("interval") or [None, None]
    est = PerformanceEstimate(
        project_id=project.id,
        model_version_id=mv.id,
        calibration_profile_id=prof.id if prof else None,
        source=req["source"],
        dataset_version_id=dv.id if dv else None,
        window_start=window[0],
        window_end=window[1],
        kind=result["kind"],
        value=result.get("value"),
        interval_low=interval[0],
        interval_high=interval[1],
        threshold=threshold,
        sample_size=int(result.get("n") or 0),
        measured_value=measured[0],
        measured_rows=measured[1],
        result=result,
        reportable=not reasons,
        non_reportable_reason="; ".join(reasons) or None,
        created_by=user_id,
        created_at=datetime.now(UTC),
    )
    db.add(est)
    db.flush()
    return est
