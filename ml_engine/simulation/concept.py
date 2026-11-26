"""Controlled concept-drift environments.

Here the *relationship* between features and label changes while the feature
distribution can stay fixed, which is genuine concept drift (P(y | x)
changes). Changing input values alone is covariate drift and is not called
concept drift anywhere in DriftLens.

Streams:
* ``sea``      - SEA concepts (Street & Kim, 2001): y = x1 + x2 <= theta, theta changes.
* ``hyperplane`` - rotating hyperplane: weights rotate at the change point.
* ``fraud``    - the fraud demo's tactic switch (concept 0 -> 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ml_engine.datasets.synthetic import fraud_oracle, make_fraud
from ml_engine.simulation.patterns import Pattern, make_schedule

ConceptStream = Literal["sea", "hyperplane", "fraud"]


@dataclass
class ConceptDriftData:
    frame: pd.DataFrame
    target: str
    features: list[str]
    concept: np.ndarray  # 0 = old concept, 1 = new concept, per row
    change_points: list[int]
    drift_start: int
    stream: str
    seed: int


def generate_concept_stream(
    stream: ConceptStream,
    n: int,
    start: int,
    seed: int,
    pattern: Pattern = "sudden",
    duration: int = 0,
    label_noise: float = 0.05,
) -> ConceptDriftData:
    rng = np.random.default_rng(seed)
    sched = make_schedule(
        pattern,
        n,
        start,
        1.0,
        rng,
        duration=duration,
        period=max(duration * 2, 1) if pattern == "recurring" else 0,
    )
    concept = (sched.severity >= 0.5).astype(int) if pattern != "incremental" else None

    if stream == "sea":
        x = rng.uniform(0, 10, (n, 3))
        theta = (
            np.where(sched.severity >= 0.5, 7.0, 9.0)
            if concept is not None
            else 9.0 - 2.0 * sched.severity
        )
        y = (x[:, 0] + x[:, 1] <= theta).astype(int)
        frame = pd.DataFrame(x, columns=["x1", "x2", "x3"])
    elif stream == "hyperplane":
        x = rng.uniform(-1, 1, (n, 4))
        w_old, w_new = np.array([1.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0])
        mix = sched.severity if concept is None else concept.astype(float)
        w = (1 - mix)[:, None] * w_old + mix[:, None] * w_new
        y = (np.sum(x * w, axis=1) > 0).astype(int)
        frame = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"])
    elif stream == "fraud":
        frame = make_fraud(n, seed).frame.drop(columns="is_fraud")
        c = concept if concept is not None else (rng.random(n) < sched.severity).astype(int)
        y = np.where(c == 1, fraud_oracle(frame, rng, 1), fraud_oracle(frame, rng, 0))
    else:
        raise ValueError(f"unknown stream {stream!r}")

    flip = rng.random(n) < label_noise
    y = np.where(flip, 1 - y, y)
    frame = frame.assign(label=y)
    per_row = concept if concept is not None else sched.severity
    return ConceptDriftData(
        frame,
        "label",
        [c for c in frame.columns if c != "label"],
        np.asarray(per_row),
        sched.change_points,
        start,
        stream,
        seed,
    )
