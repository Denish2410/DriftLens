"""Temporal drift patterns as per-row severity schedules.

* sudden      - severity jumps from 0 to ``severity`` at ``start``.
* incremental - severity rises linearly from 0 to ``severity`` over ``duration`` rows.
* gradual     - each row is drawn from the drifted concept with a probability
                that ramps from 0 to 1 over ``duration`` rows (old and new
                concepts interleave), so per-row severity is either 0 or ``severity``.
* recurring   - drift switches on for ``duration`` rows every ``period`` rows.

The schedule also yields the ground-truth drift location used to score detectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Pattern = Literal["sudden", "gradual", "incremental", "recurring"]


@dataclass(frozen=True)
class Schedule:
    severity: np.ndarray
    drift_start: int | None
    drift_end: int | None
    change_points: list[int]


def make_schedule(
    pattern: Pattern,
    n: int,
    start: int,
    severity: float,
    rng: np.random.Generator,
    duration: int = 0,
    period: int = 0,
) -> Schedule:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= start < n:
        raise ValueError("start must lie inside the stream")
    if not 0 <= severity <= 1:
        raise ValueError("severity must be in [0, 1]")
    s = np.zeros(n)
    if pattern == "sudden":
        s[start:] = severity
        return Schedule(s, start, n, [start])
    if duration <= 0:
        raise ValueError(f"{pattern} drift requires a positive duration")
    end = min(n, start + duration)
    ramp = np.clip((np.arange(n) - start) / duration, 0, 1)
    if pattern == "incremental":
        s = ramp * severity
        return Schedule(s, start, end, [start])
    if pattern == "gradual":
        s = (rng.random(n) < ramp) * severity
        return Schedule(s.astype(float), start, end, [start])
    if pattern == "recurring":
        if period <= duration:
            raise ValueError("recurring drift requires period > duration")
        points = []
        for p in range(start, n, period):
            s[p : min(n, p + duration)] = severity
            points.extend([p, min(n, p + duration)])
        return Schedule(s, start, None, [p for p in points if p < n])
    raise ValueError(f"unknown pattern {pattern!r}")
