"""Prediction adapters: the only way DriftLens runs model inference.

``PipelineAdapter`` wraps a model trained by DriftLens itself. Persisted
artifacts are loaded only through ``load_trusted_artifact``, which verifies the
SHA-256 checksum recorded at training time before deserialising; arbitrary
user uploads never reach joblib/pickle. External models are supported as
metadata-only (predictions are ingested via the SDK) - DriftLens does not
execute untrusted model code.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd

from ml_engine.models.training import TrainedModel


class PredictionAdapter(Protocol):
    task: str
    features: list[str]
    classes: list[Any] | None

    def predict(self, frame: pd.DataFrame) -> np.ndarray: ...

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray | None: ...


class PipelineAdapter:
    def __init__(self, model: TrainedModel) -> None:
        self.pipeline = model.pipeline
        self.task = model.config.task
        self.features = list(model.config.features)
        self.classes = model.classes
        self.positive_label = model.config.positive_label

    def _x(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValueError(f"input is missing model features: {missing}")
        return frame[self.features]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.pipeline.predict(self._x(frame))
        if self.classes is None:
            return np.asarray(raw, dtype=float)
        return np.asarray(self.classes)[np.asarray(raw, dtype=int)]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray | None:
        if self.classes is None:
            return None
        proba = self.pipeline.predict_proba(self._x(frame))
        if len(self.classes) == 2:
            return (
                proba[:, self.classes.index(self.positive_label)]
                if self.positive_label in self.classes
                else proba[:, 1]
            )
        return proba


def save_trusted_artifact(model: TrainedModel, directory: Path, name: str) -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    data = model.artifact_bytes()
    path = directory / f"{name}.joblib"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def load_trusted_artifact(path: Path, expected_sha256: str, storage_root: Path) -> Any:
    """Load a DriftLens-produced artifact after path and checksum verification."""
    resolved, root = path.resolve(), storage_root.resolve()
    if root not in resolved.parents:
        raise PermissionError("artifact path escapes the storage root")
    data = resolved.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise PermissionError("artifact checksum mismatch; refusing to deserialise")
    return joblib.load(io.BytesIO(data))
