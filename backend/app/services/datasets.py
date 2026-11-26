"""Dataset ingestion, versioning, validation and loading."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailed
from app.models import Dataset, DatasetVersion
from app.services import storage
from ml_engine.quality.checks import compare_schemas, infer_schema, profile_dataset


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def validate_roles(df: pd.DataFrame, roles: dict[str, Any]) -> None:
    for key in ("target_column", "prediction_column", "probability_column", "timestamp_column"):
        col = roles.get(key)
        if col and col not in df.columns:
            raise ValidationFailed(f"{key} '{col}' is not a column of the dataset")
    unknown = [c for c in roles.get("excluded_columns", []) if c not in df.columns]
    if unknown:
        raise ValidationFailed(f"excluded columns not found: {unknown}")
    if roles.get("timestamp_column"):
        ts = pd.to_datetime(
            df[roles["timestamp_column"]], errors="coerce", utc=True, format="mixed"
        )
        if ts.notna().mean() < 0.95:
            raise ValidationFailed("timestamp column could not be parsed for most rows")
    if roles.get("probability_column"):
        p = pd.to_numeric(df[roles["probability_column"]], errors="coerce")
        if p.dropna().between(0, 1).mean() < 1.0:
            raise ValidationFailed("probability column must contain values in [0, 1]")


def create_version(
    db: Session,
    dataset: Dataset,
    data: bytes,
    filename: str,
    fmt: str,
    roles: dict[str, Any],
    source: str = "upload",
    lineage: dict[str, Any] | None = None,
) -> DatasetVersion:
    df = storage.parse_bytes(data, fmt)
    validate_roles(df, roles)
    key, sha = storage.save_bytes(dataset.project_id, "datasets", data, fmt)
    next_version = (
        db.scalar(
            select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == dataset.id)
        )
        or 0
    ) + 1
    dv = DatasetVersion(
        dataset_id=dataset.id,
        version=next_version,
        storage_key=key,
        original_filename=filename[:255],
        file_format=fmt,
        sha256=sha,
        size_bytes=len(data),
        row_count=len(df),
        column_count=df.shape[1],
        schema=_jsonable(infer_schema(df)),
        profile=_jsonable(profile_dataset(df)),
        source=source,
        lineage=lineage or {},
        target_column=roles.get("target_column"),
        prediction_column=roles.get("prediction_column"),
        probability_column=roles.get("probability_column"),
        timestamp_column=roles.get("timestamp_column"),
        excluded_columns=list(roles.get("excluded_columns", [])),
    )
    db.add(dv)
    db.flush()
    return dv


def create_version_from_frame(
    db: Session,
    dataset: Dataset,
    df: pd.DataFrame,
    filename: str,
    roles: dict[str, Any],
    source: str,
    lineage: dict[str, Any],
) -> DatasetVersion:
    data = df.to_csv(index=False).encode()
    return create_version(db, dataset, data, filename, "csv", roles, source, lineage)


def load(dv: DatasetVersion) -> pd.DataFrame:
    return storage.load_frame(dv.storage_key, dv.file_format, dv.sha256)


def feature_columns(dv: DatasetVersion) -> list[str]:
    reserved = {
        dv.target_column,
        dv.prediction_column,
        dv.probability_column,
        dv.timestamp_column,
        *dv.excluded_columns,
    }
    return [c for c in dv.schema if c not in reserved]


def preview(dv: DatasetVersion, rows: int = 50) -> dict[str, Any]:
    df = load(dv).head(rows)
    return {
        "columns": list(df.columns),
        "rows": _jsonable(df.astype(object).where(df.notna(), None).to_dict("records")),
    }


def schema_diff(reference: DatasetVersion, current: DatasetVersion) -> dict[str, Any]:
    return compare_schemas(reference.schema, current.schema)
