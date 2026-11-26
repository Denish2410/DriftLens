"""Lightweight DriftLens monitoring client.

Design goals:
* never break the caller's inference path - network failures are swallowed,
  logged and counted (``fail_silently=True`` by default);
* batch events in memory and flush on size or on demand;
* drop configured sensitive features before anything leaves the process;
* stdlib only (urllib), so it can be vendored into any service.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

log = logging.getLogger("driftlens_sdk")


class DriftLensClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_version_id: int,
        batch_size: int = 100,
        timeout: float = 2.0,
        exclude_features: Iterable[str] = (),
        fail_silently: bool = True,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model_version_id = model_version_id
        self.batch_size = max(1, min(batch_size, 1000))
        self.timeout = timeout
        self.exclude = set(exclude_features)
        self.fail_silently = fail_silently
        self._buffer: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.dropped_events = 0

    # ------------------------------------------------------------------ public
    def log_prediction(
        self,
        features: Mapping[str, Any],
        prediction: Any,
        probabilities: Any | None = None,
        prediction_id: str | None = None,
        latency_ms: float | None = None,
        actual: Any | None = None,
        timestamp: datetime | None = None,
    ) -> str:
        """Queue one prediction; returns its prediction_id (generated if absent)."""
        pid = prediction_id or uuid.uuid4().hex
        event = {
            "model_version_id": self.model_version_id,
            "prediction_id": pid,
            "timestamp": (timestamp or datetime.now(UTC)).isoformat(),
            "features": {k: _plain(v) for k, v in features.items() if k not in self.exclude},
            "prediction": _plain(prediction),
            "probabilities": _plain(probabilities),
            "latency_ms": latency_ms,
            "actual": _plain(actual),
        }
        with self._lock:
            self._buffer.append(event)
            full = len(self._buffer) >= self.batch_size
        if full:
            self.flush()
        return pid

    def log_label(self, prediction_id: str, label: Any) -> bool:
        """Send a delayed ground-truth label for an earlier prediction."""
        return (
            self._post(
                "/ingest/labels",
                {
                    "labels": [
                        {
                            "model_version_id": self.model_version_id,
                            "prediction_id": prediction_id,
                            "label": _plain(label),
                        }
                    ]
                },
            )
            is not None
        )

    def flush(self) -> dict[str, Any] | None:
        with self._lock:
            batch, self._buffer = self._buffer, []
        if not batch:
            return None
        result = self._post("/ingest/predictions", {"events": batch})
        if result is None:
            self.dropped_events += len(batch)
        return result

    def __enter__(self) -> DriftLensClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.flush()

    # ------------------------------------------------------------------ internals
    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
        req = urllib.request.Request(  # noqa: S310 - scheme validated in __init__
            self.base_url + path,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "X-API-Key": self._api_key},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                return json.loads(resp.read().decode() or "{}")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            if not self.fail_silently:
                raise
            log.warning("DriftLens ingestion failed (%s); inference unaffected", type(exc).__name__)
            return None


def _plain(value: Any) -> Any:
    """Convert numpy scalars/arrays to JSON-native types without importing numpy."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value
