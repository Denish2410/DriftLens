"""Training of trusted, internally supported models.

Only models produced here are ever persisted with joblib, and only DriftLens
itself loads them back (see ``adapters``). Uploaded pickle/joblib files are
never deserialised.

Splitting is time-aware when a timestamp column is given (train on the past,
test on the future) and stratified otherwise for classification. All
preprocessing is fitted on the training split only.
"""

from __future__ import annotations

import hashlib
import io
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml_engine.performance.metrics import classification_metrics, regression_metrics
from ml_engine.preprocessing.pipeline import build_preprocessor

Task = Literal["binary_classification", "multiclass_classification", "regression"]

ALGORITHMS: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "task": "classification",
        "factory": LogisticRegression,
        "defaults": {"max_iter": 1000, "C": 1.0},
    },
    "random_forest": {
        "task": "both",
        "defaults": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "n_jobs": 1},
    },
    "gradient_boosting": {
        "task": "both",
        "defaults": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
    },
    "xgboost": {
        "task": "both",
        "defaults": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.9,
            "n_jobs": 1,
        },
    },
    "ridge": {"task": "regression", "factory": Ridge, "defaults": {"alpha": 1.0}},
}


def _estimator(algorithm: str, task: Task, params: dict[str, Any], seed: int) -> Any:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unsupported algorithm {algorithm!r}; choose from {sorted(ALGORITHMS)}")
    spec = ALGORITHMS[algorithm]
    is_reg = task == "regression"
    allowed = {"classification": not is_reg, "regression": is_reg, "both": True}[spec["task"]]
    if not allowed:
        raise ValueError(f"{algorithm} does not support task {task}")
    kw = {**spec["defaults"], **params}
    if algorithm == "random_forest":
        return (RandomForestRegressor if is_reg else RandomForestClassifier)(
            random_state=seed, **kw
        )
    if algorithm == "gradient_boosting":
        return (GradientBoostingRegressor if is_reg else GradientBoostingClassifier)(
            random_state=seed, **kw
        )
    if algorithm == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        return (XGBRegressor if is_reg else XGBClassifier)(random_state=seed, **kw)
    if algorithm == "ridge":
        return Ridge(random_state=seed, **kw)
    return LogisticRegression(random_state=seed, **kw)


@dataclass
class TrainingConfig:
    task: Task
    target: str
    features: list[str]
    categorical: list[str] = field(default_factory=list)
    algorithm: str = "random_forest"
    params: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    test_size: float = 0.25
    timestamp_column: str | None = None
    positive_label: Any = 1


@dataclass
class TrainedModel:
    pipeline: Pipeline
    config: TrainingConfig
    classes: list[Any] | None
    test_metrics: dict[str, Any]
    train_rows: int
    test_rows: int
    training_seconds: float
    environment: dict[str, str]
    test_frame: pd.DataFrame

    def artifact_bytes(self) -> bytes:
        buf = io.BytesIO()
        joblib.dump(self.pipeline, buf)
        return buf.getvalue()

    def checksum(self) -> str:
        return hashlib.sha256(self.artifact_bytes()).hexdigest()


def split_frame(df: pd.DataFrame, cfg: TrainingConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < cfg.test_size < 1:
        raise ValueError("test_size must be in (0, 1)")
    labelled = df[df[cfg.target].notna()]
    if cfg.timestamp_column:
        ordered = (
            labelled.assign(
                _ts=pd.to_datetime(
                    labelled[cfg.timestamp_column], utc=True, errors="coerce", format="mixed"
                )
            )
            .sort_values("_ts", kind="stable")
            .drop(columns="_ts")
        )
        cut = int(len(ordered) * (1 - cfg.test_size))
        return ordered.iloc[:cut], ordered.iloc[cut:]
    strat = labelled[cfg.target] if cfg.task != "regression" else None
    train, test = train_test_split(
        labelled, test_size=cfg.test_size, random_state=cfg.seed, stratify=strat
    )
    return train, test


def train_model(df: pd.DataFrame, cfg: TrainingConfig) -> TrainedModel:
    missing = [c for c in [*cfg.features, cfg.target] if c not in df.columns]
    if missing:
        raise ValueError(f"columns not found: {missing}")
    if cfg.target in cfg.features:
        raise ValueError("target must not be used as a feature (label leakage)")
    numerical = [f for f in cfg.features if f not in cfg.categorical]
    train, test = split_frame(df, cfg)
    if len(train) < 20 or len(test) < 10:
        raise ValueError("not enough labelled rows to train and evaluate")
    y_train = train[cfg.target]
    classes = None
    if cfg.task != "regression":
        classes = sorted(y_train.unique().tolist())
        if len(classes) < 2:
            raise ValueError("training data contains a single class")
        y_fit = y_train.map({c: i for i, c in enumerate(classes)}).to_numpy()
    else:
        y_fit = y_train.to_numpy(float)
    scale = cfg.algorithm in ("logistic_regression", "ridge")
    pipe = Pipeline(
        [
            ("preprocess", build_preprocessor(numerical, cfg.categorical, scale=scale)),
            ("model", _estimator(cfg.algorithm, cfg.task, cfg.params, cfg.seed)),
        ]
    )
    start = time.perf_counter()
    pipe.fit(train[cfg.features], y_fit)
    elapsed = time.perf_counter() - start

    model = TrainedModel(
        pipe,
        cfg,
        classes,
        {},
        len(train),
        len(test),
        elapsed,
        {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        test.reset_index(drop=True),
    )
    from ml_engine.models.adapters import PipelineAdapter

    adapter = PipelineAdapter(model)
    preds = adapter.predict(test)
    if cfg.task == "regression":
        model.test_metrics = regression_metrics(test[cfg.target], preds)
    else:
        model.test_metrics = classification_metrics(
            test[cfg.target],
            preds,
            adapter.predict_proba(test),
            labels=classes,
            positive_label=cfg.positive_label,
        )
    return model
