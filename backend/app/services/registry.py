"""Model registry helpers: loading executable (trusted) versions and promotion."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session

from app.core.errors import ValidationFailed
from app.models import MLModel, ModelVersion
from app.services import audit
from app.services.storage import resolve_key, storage_root
from ml_engine.models.adapters import load_trusted_artifact


class StoredPipelineAdapter:
    """Adapter around a checksum-verified, DriftLens-trained pipeline."""

    def __init__(self, mv: ModelVersion, task: str) -> None:
        if mv.source != "internal" or not mv.artifact_path or not mv.artifact_sha256:
            raise ValidationFailed(
                "This model version is metadata-only; DriftLens does not execute external "
                "model code. Train an internal version or ingest predictions via the SDK."
            )
        self.pipeline = load_trusted_artifact(
            resolve_key(mv.artifact_path), mv.artifact_sha256, storage_root()
        )
        self.task = task
        self.features = list(mv.features)
        cfg = mv.training_config
        self.classes = cfg.get("classes")
        self.positive_label = cfg.get("positive_label", 1)

    def _x(self, frame):  # type: ignore[no-untyped-def]
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValidationFailed(f"dataset is missing model features: {missing}")
        return frame[self.features]

    def predict(self, frame):  # type: ignore[no-untyped-def]
        import numpy as np

        raw = self.pipeline.predict(self._x(frame))
        if self.classes is None:
            return np.asarray(raw, dtype=float)
        return np.asarray(self.classes)[np.asarray(raw, dtype=int)]

    def predict_proba(self, frame):  # type: ignore[no-untyped-def]
        if self.classes is None:
            return None
        proba = self.pipeline.predict_proba(self._x(frame))
        if len(self.classes) == 2:
            idx = (
                self.classes.index(self.positive_label)
                if self.positive_label in self.classes
                else 1
            )
            return proba[:, idx]
        return proba


def promote(db: Session, model: MLModel, mv: ModelVersion, user_id: int) -> MLModel:
    if mv.model_id != model.id:
        raise ValidationFailed("version does not belong to this model")
    if model.status == "archived":
        raise ValidationFailed("cannot promote a version of an archived model")
    previous = model.active_version_id
    model.active_version_id = mv.id
    audit.record(
        db,
        "model.promote",
        "model",
        model.id,
        user_id=user_id,
        project_id=model.project_id,
        details={"from_version_id": previous, "to_version_id": mv.id},
    )
    return model


def artifact_dir(project_id: int) -> Path:
    return resolve_key(f"projects/{project_id}/models")
