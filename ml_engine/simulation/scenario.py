"""Reproducible drift scenarios with full provenance metadata.

A scenario applies one perturbation following one temporal pattern to a copy
of a source dataset. The original is never modified (its checksum is recorded
before and verified after), and the same configuration + seed always produces
byte-identical output.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.simulation.patterns import Pattern, make_schedule
from ml_engine.simulation.perturbations import PERTURBATIONS, apply_perturbation


def frame_checksum(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Scenario:
    name: str
    perturbation: str
    features: list[str]
    severity: float
    seed: int
    pattern: Pattern = "sudden"
    start: int = 0
    duration: int = 0
    period: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.perturbation not in PERTURBATIONS:
            raise ValueError(f"unknown perturbation {self.perturbation!r}")
        if not 0 <= self.severity <= 1:
            raise ValueError("severity must be in [0, 1]")
        if not self.features and PERTURBATIONS[self.perturbation].applies_to != "target":
            raise ValueError("at least one feature is required")


@dataclass
class SimulationResult:
    generated: pd.DataFrame
    metadata: dict[str, Any]


def _column_summary(
    before: pd.DataFrame, after: pd.DataFrame, features: list[str]
) -> list[dict[str, Any]]:
    rows = []
    for f in features:
        a, b = before[f], after[f]
        entry: dict[str, Any] = {
            "feature": f,
            "missing_rate_before": float(a.isna().mean()),
            "missing_rate_after": float(b.isna().mean()),
        }
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            entry.update(
                mean_before=float(a.mean()),
                mean_after=float(b.mean()),
                std_before=float(a.std()),
                std_after=float(b.std()),
            )
        else:
            entry.update(
                top_before=a.astype(str).value_counts(normalize=True).head(5).round(4).to_dict(),
                top_after=b.astype(str).value_counts(normalize=True).head(5).round(4).to_dict(),
            )
        rows.append(entry)
    return rows


def run_scenario(
    source: pd.DataFrame, scenario: Scenario, source_ref: str = "inline", target: str | None = None
) -> SimulationResult:
    original_checksum = frame_checksum(source)
    rng = np.random.default_rng(scenario.seed)
    spec = PERTURBATIONS[scenario.perturbation]
    params = dict(scenario.params)
    if scenario.perturbation == "class_prevalence_shift":
        params.setdefault("target", target or "")

    if spec.supports_row_severity:
        sched = make_schedule(
            scenario.pattern,
            len(source),
            scenario.start,
            scenario.severity,
            rng,
            duration=scenario.duration,
            period=scenario.period,
        )
        generated = apply_perturbation(
            scenario.perturbation, source, scenario.features, sched.severity, rng, **params
        )
        location = {
            "drift_start": sched.drift_start,
            "drift_end": sched.drift_end,
            "change_points": sched.change_points,
        }
    else:
        if scenario.pattern != "sudden" or scenario.start != 0:
            raise ValueError(f"{scenario.perturbation} only supports whole-batch application")
        generated = apply_perturbation(
            scenario.perturbation, source, scenario.features, scenario.severity, rng, **params
        )
        location = {"drift_start": 0, "drift_end": len(generated), "change_points": [0]}

    if frame_checksum(source) != original_checksum:  # defensive: never mutate the source
        raise RuntimeError("source dataset was modified during simulation")

    label_note = {
        "preserved": "Labels kept under the measurement-corruption assumption.",
        "resampled": "Rows were resampled, not modified; labels remain real.",
        "requires_oracle": "Inputs now describe a different population; original labels are "
        "invalid unless relabelled by a ground-truth oracle.",
    }[spec.label_policy]
    meta = {
        "scenario": asdict(scenario),
        "scenario_type": "covariate_shift" if spec.applies_to != "target" else "prior_shift",
        "label_policy": spec.label_policy,
        "label_policy_note": label_note,
        "ground_truth": location,
        "original_dataset": {"ref": source_ref, "rows": len(source), "checksum": original_checksum},
        "generated_dataset": {"rows": len(generated), "checksum": frame_checksum(generated)},
        "before_after": _column_summary(source, generated, scenario.features)
        if scenario.features
        else [],
    }
    return SimulationResult(generated, meta)
