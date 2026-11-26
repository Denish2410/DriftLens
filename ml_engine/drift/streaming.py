"""Sequential (streaming) change detectors.

* ADWIN (Bifet & Gavalda, 2007) via River: adaptive window that drops old data
  when two sub-windows have significantly different means.
* Page-Hinkley: cumulative deviation from the running mean; detects an
  increase in the mean of a monitored signal.
* DDM (Gama et al., 2004): monitors a binary error stream (1 = wrong
  prediction) and signals when p_t + s_t >= p_min + 3 s_min. Requires labels.

All detectors expose ``update(value) -> bool`` and ``run(stream)`` which
returns the indices where drift was signalled.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StreamResult:
    detector: str
    detector_version: str
    n_observations: int
    detections: list[int]
    warnings: list[int] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    interpretation: str = ""

    @property
    def drift_detected(self) -> bool:
        return bool(self.detections)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["drift_detected"] = self.drift_detected
        return out


class StreamDetector(ABC):
    name: str = "stream"
    version: str = "1.0.0"
    requires_binary_input: bool = False

    def __init__(self) -> None:
        self.n_seen = 0
        self.in_warning = False

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def _update(self, value: float) -> bool: ...

    @abstractmethod
    def parameters(self) -> dict[str, Any]: ...

    def update(self, value: float) -> bool:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError("stream values must be finite")
        if self.requires_binary_input and v not in (0.0, 1.0):
            raise ValueError(f"{self.name} expects a binary error stream of 0/1 values")
        self.n_seen += 1
        return self._update(v)

    def run(self, stream: Any) -> StreamResult:
        start = time.perf_counter()
        self.reset()
        detections, warnings = [], []
        values = np.asarray(stream, dtype=float)
        for i, v in enumerate(values):
            if self.update(v):
                detections.append(i)
            elif self.in_warning:
                warnings.append(i)
        msg = f"{self.name} signalled drift at {len(detections)} point(s)" + (
            f", first at index {detections[0]}." if detections else "."
        )
        return StreamResult(
            self.name,
            self.version,
            len(values),
            detections,
            warnings,
            self.parameters(),
            (time.perf_counter() - start) * 1000.0,
            msg,
        )


class ADWINDetector(StreamDetector):
    name = "adwin"

    def __init__(
        self,
        delta: float = 0.002,
        clock: int = 32,
        min_window_length: int = 5,
        grace_period: int = 10,
    ) -> None:
        if not 0 < delta < 1:
            raise ValueError("delta must be in (0, 1)")
        self.delta, self.clock = delta, clock
        self.min_window_length, self.grace_period = min_window_length, grace_period
        super().__init__()
        self.reset()

    def reset(self) -> None:
        from river.drift import ADWIN

        self.n_seen = 0
        self._adwin = ADWIN(
            delta=self.delta,
            clock=self.clock,
            min_window_length=self.min_window_length,
            grace_period=self.grace_period,
        )

    def _update(self, value: float) -> bool:
        self._adwin.update(value)
        return bool(self._adwin.drift_detected)

    def parameters(self) -> dict[str, Any]:
        return {
            "delta": self.delta,
            "clock": self.clock,
            "min_window_length": self.min_window_length,
            "grace_period": self.grace_period,
        }


class PageHinkleyDetector(StreamDetector):
    """Detects increases in the mean: m_t = sum(x_i - mean_i - delta), PH_t = m_t - min m."""

    name = "page_hinkley"

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 50.0,
        alpha: float = 1.0,
        min_instances: int = 30,
    ) -> None:
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        if not 0 < alpha <= 1:
            raise ValueError("alpha (forgetting factor) must be in (0, 1]")
        self.delta, self.threshold, self.alpha, self.min_instances = (
            delta,
            threshold,
            alpha,
            min_instances,
        )
        super().__init__()
        self.reset()

    def reset(self) -> None:
        self.n_seen = 0
        self._count = 0
        self._mean = 0.0
        self._cum = 0.0
        self._min_cum = 0.0

    def _update(self, value: float) -> bool:
        self._count += 1
        self._mean += (value - self._mean) / self._count
        self._cum = self.alpha * self._cum + (value - self._mean - self.delta)
        self._min_cum = min(self._min_cum, self._cum)
        if self._count >= self.min_instances and self._cum - self._min_cum > self.threshold:
            self.reset_state_after_drift()
            return True
        return False

    def reset_state_after_drift(self) -> None:
        self._count, self._mean, self._cum, self._min_cum = 0, 0.0, 0.0, 0.0

    def parameters(self) -> dict[str, Any]:
        return {
            "delta": self.delta,
            "threshold": self.threshold,
            "alpha": self.alpha,
            "min_instances": self.min_instances,
        }


class DDMDetector(StreamDetector):
    """Drift Detection Method on a binary error stream."""

    name = "ddm"
    requires_binary_input = True

    def __init__(
        self, warning_level: float = 2.0, drift_level: float = 3.0, min_instances: int = 30
    ) -> None:
        if not 0 < warning_level < drift_level:
            raise ValueError("require 0 < warning_level < drift_level")
        self.warning_level, self.drift_level, self.min_instances = (
            warning_level,
            drift_level,
            min_instances,
        )
        super().__init__()
        self.reset()

    def reset(self) -> None:
        self.n_seen = 0
        self._restart()

    def _restart(self) -> None:
        self._n = 0
        self._p = 1.0
        self._s = 0.0
        self._p_min = math.inf
        self._s_min = math.inf
        self.in_warning = False

    def _update(self, value: float) -> bool:
        self._n += 1
        self._p += (value - self._p) / self._n
        self._s = math.sqrt(self._p * (1 - self._p) / self._n)
        if self._n < self.min_instances:
            return False
        if self._p + self._s <= self._p_min + self._s_min:
            self._p_min, self._s_min = self._p, self._s
        level = self._p + self._s
        if level >= self._p_min + self.drift_level * self._s_min:
            self._restart()
            return True
        self.in_warning = level >= self._p_min + self.warning_level * self._s_min
        return False

    def parameters(self) -> dict[str, Any]:
        return {
            "warning_level": self.warning_level,
            "drift_level": self.drift_level,
            "min_instances": self.min_instances,
        }


STREAM_DETECTORS: dict[str, type[StreamDetector]] = {
    "adwin": ADWINDetector,
    "page_hinkley": PageHinkleyDetector,
    "ddm": DDMDetector,
}
