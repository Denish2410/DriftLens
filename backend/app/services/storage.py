"""Safe file storage and dataset parsing.

* Files live under ``storage_dir`` with server-generated names; user-supplied
  filenames are never used as paths (prevents path traversal).
* Uploads are size-limited while streaming, parsed with pandas without code
  execution, and rejected when rows/columns exceed configured limits.
* Source bytes are stored unchanged; DriftLens never silently alters them.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import uuid
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from app.core.config import get_settings
from app.core.errors import PayloadTooLarge, ValidationFailed

CHUNK = 1024 * 1024
ALLOWED = {"csv", "json"}


def storage_root() -> Path:
    root = get_settings().storage_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_key(key: str) -> Path:
    root = storage_root()
    path = (root / key).resolve()
    if root not in path.parents:
        raise ValidationFailed("Invalid storage key")
    return path


def read_limited(stream: BinaryIO, limit: int) -> bytes:
    buf, total = io.BytesIO(), 0
    while chunk := stream.read(CHUNK):
        total += len(chunk)
        if total > limit:
            raise PayloadTooLarge(f"Upload exceeds {limit // (1024 * 1024)} MB limit")
        buf.write(chunk)
    return buf.getvalue()


def detect_format(filename: str) -> str:
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext not in ALLOWED:
        raise ValidationFailed("Only .csv and .json uploads are supported")
    return ext


def parse_bytes(data: bytes, fmt: str) -> pd.DataFrame:
    s = get_settings()
    if not data.strip():
        raise ValidationFailed("Uploaded file is empty")
    try:
        if fmt == "csv":
            first_line = data.split(b"\n", 1)[0].decode("utf-8").strip("\r\ufeff")
            header = next(csv.reader([first_line]), [])
            if len(set(header)) != len(header):
                raise ValidationFailed("Column names must be unique")
            df = pd.read_csv(
                io.BytesIO(data),
                nrows=s.max_dataset_rows + 1,
                low_memory=False,
                encoding_errors="strict",
            )
        else:
            parsed = json.loads(data.decode("utf-8"))
            if isinstance(parsed, dict) and "records" in parsed:
                parsed = parsed["records"]
            if not isinstance(parsed, list) or not all(isinstance(r, dict) for r in parsed):
                raise ValidationFailed("JSON must be a list of objects (or {'records': [...]})")
            df = pd.DataFrame.from_records(parsed[: s.max_dataset_rows + 1])
    except (UnicodeDecodeError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        raise ValidationFailed(f"Could not parse {fmt.upper()} file: {type(exc).__name__}") from exc
    if len(df) > s.max_dataset_rows:
        raise PayloadTooLarge(f"Dataset exceeds {s.max_dataset_rows} rows")
    if df.shape[1] > s.max_dataset_columns:
        raise PayloadTooLarge(f"Dataset exceeds {s.max_dataset_columns} columns")
    if df.empty or df.shape[1] == 0:
        raise ValidationFailed("Dataset has no rows or columns")
    cols = [str(c).strip() for c in df.columns]
    if any(not c or re.match(r"^Unnamed: \d+$", c) for c in cols):
        raise ValidationFailed("Every column needs a non-empty header")
    if len(set(cols)) != len(cols):
        raise ValidationFailed("Column names must be unique")
    df.columns = cols
    return df


def save_bytes(project_id: int, kind: str, data: bytes, ext: str) -> tuple[str, str]:
    key = f"projects/{project_id}/{kind}/{uuid.uuid4().hex}.{ext}"
    path = resolve_key(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return key, hashlib.sha256(data).hexdigest()


def load_frame(key: str, fmt: str, expected_sha256: str | None = None) -> pd.DataFrame:
    data = resolve_key(key).read_bytes()
    if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValidationFailed("Stored dataset failed checksum verification")
    return parse_bytes(data, fmt)
