"""SDK ingestion (API-key auth) and authenticated read access to ingested data."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Query, status
from sqlalchemy import func, select

from app.api.deps import DB, IngestionProject, OwnedProject
from app.models import GroundTruthLabel, MLModel, PredictionEvent
from app.repositories.scoped import get_model_version
from app.schemas.operations import LabelBatch, PredictionBatch
from app.services import ingestion as svc
from app.services.datasets import _jsonable
from ml_engine.performance.metrics import classification_metrics, regression_metrics

ingest = APIRouter(prefix="/ingest", tags=["ingestion"])


def _label_str(v: Any) -> str:
    """Normalise labels so 1, 1.0 and "1" compare equal after JSON round-trips."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


router = APIRouter(prefix="/projects/{project_id}", tags=["ingestion"])


@ingest.post("/predictions", status_code=status.HTTP_202_ACCEPTED)
def ingest_predictions(body: PredictionBatch, project: IngestionProject, db: DB) -> dict[str, int]:
    return svc.ingest_predictions(db, project, [e.model_dump() for e in body.events])


@ingest.post("/labels", status_code=status.HTTP_202_ACCEPTED)
def ingest_labels(body: LabelBatch, project: IngestionProject, db: DB) -> dict[str, int]:
    return svc.ingest_labels(db, project, [lab.model_dump() for lab in body.labels])


@router.get("/predictions/stats")
def prediction_stats(
    project: OwnedProject, db: DB, model_version_id: int = Query(...)
) -> dict[str, Any]:
    mv = get_model_version(db, model_version_id, project.id)
    model = db.get(MLModel, mv.model_id)
    assert model is not None
    n_pred = (
        db.scalar(
            select(func.count())
            .select_from(PredictionEvent)
            .where(PredictionEvent.model_version_id == mv.id)
        )
        or 0
    )
    n_lab = (
        db.scalar(
            select(func.count())
            .select_from(GroundTruthLabel)
            .where(GroundTruthLabel.model_version_id == mv.id)
        )
        or 0
    )
    frame = svc.joined_frame(db, mv.id)
    out: dict[str, Any] = {
        "predictions": n_pred,
        "labels": n_lab,
        "matched": 0,
        "performance": None,
    }
    if frame.empty:
        return out
    lat = frame["_latency_ms"].dropna()
    out["latency_ms"] = (
        None
        if lat.empty
        else {
            "p50": float(np.percentile(lat, 50)),
            "p95": float(np.percentile(lat, 95)),
            "mean": float(lat.mean()),
        }
    )
    labelled = frame[frame["_actual"].notna()]
    out["matched"] = len(labelled)
    if labelled.empty:
        out["performance_note"] = "No labels matched yet; measured performance unavailable."
        return out
    if model.task == "regression":
        out["performance"] = regression_metrics(
            labelled["_actual"].astype(float), labelled["_prediction"].astype(float)
        )
    else:
        proba = labelled["_probability"]
        has_p = proba.notna().all() and proba.map(lambda v: isinstance(v, int | float)).all()
        out["performance"] = classification_metrics(
            labelled["_actual"].map(_label_str),
            labelled["_prediction"].map(_label_str),
            proba.astype(float).to_numpy()
            if has_p and model.task == "binary_classification"
            else None,
            positive_label="1",
        )
    return _jsonable(out)
