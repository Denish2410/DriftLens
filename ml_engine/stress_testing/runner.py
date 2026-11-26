"""Stress-testing laboratory: severity sweeps with real model inference.

For each (scenario, severity, trial) the evaluation data is perturbed with a
distinct deterministic seed, the model is run on it, and performance is
measured *only* when labels are valid for the perturbed rows:

* label policy ``preserved`` / ``resampled`` -> original labels are used;
* ``requires_oracle`` -> rows are relabelled by the dataset's ground-truth
  oracle when one is provided; otherwise performance is recorded as
  unavailable and only prediction/confidence changes are reported.

Nothing is hardcoded: every number in a result comes from an actual run.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ml_engine.models.adapters import PredictionAdapter
from ml_engine.performance.metrics import (
    HIGHER_IS_BETTER,
    classification_metrics,
    metric_value,
    regression_metrics,
)
from ml_engine.simulation.perturbations import PERTURBATIONS, apply_perturbation

Oracle = Callable[[pd.DataFrame, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class StressScenario:
    perturbation: str
    features: list[str]
    params: dict[str, Any] = field(default_factory=dict)
    label: str | None = None

    @property
    def key(self) -> str:
        return self.label or f"{self.perturbation}:{'+'.join(self.features) or 'target'}"


@dataclass
class StressTestConfig:
    scenarios: list[StressScenario]
    severities: list[float]
    metric: str
    min_acceptable: float
    trials: int = 3
    seed: int = 0
    target: str = ""
    positive_label: Any = 1
    max_rows: int = 20000

    def validate(self) -> None:
        if not self.scenarios:
            raise ValueError("at least one scenario is required")
        if not self.severities or any(not 0 <= s <= 1 for s in self.severities):
            raise ValueError("severities must be a non-empty list within [0, 1]")
        if not 1 <= self.trials <= 50:
            raise ValueError("trials must be between 1 and 50")
        if self.metric not in HIGHER_IS_BETTER:
            raise ValueError(f"unsupported metric {self.metric!r}")
        for sc in self.scenarios:
            if sc.perturbation not in PERTURBATIONS:
                raise ValueError(f"unknown perturbation {sc.perturbation!r}")


@dataclass
class TrialResult:
    scenario: str
    perturbation: str
    features: list[str]
    severity: float
    trial: int
    seed: int
    label_policy: str
    labels_source: str  # original | oracle | unavailable
    metric: str
    metric_value: float | None
    metrics: dict[str, float | None]
    prediction_shift: float | None
    mean_confidence: float | None
    latency_ms_per_row: float
    rows: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evaluate(
    adapter: PredictionAdapter, frame: pd.DataFrame, y: Any | None, positive_label: Any
) -> tuple[dict[str, Any] | None, np.ndarray, np.ndarray | None, float]:
    start = time.perf_counter()
    preds = adapter.predict(frame)
    proba = adapter.predict_proba(frame)
    latency = (time.perf_counter() - start) * 1000.0 / max(len(frame), 1)
    if y is None:
        return None, preds, proba, latency
    if adapter.task == "regression":
        rep = regression_metrics(y, preds)
    else:
        rep = classification_metrics(
            y, preds, proba, labels=adapter.classes, positive_label=positive_label
        )
    return rep, preds, proba, latency


def _prediction_summary(
    preds: np.ndarray, proba: np.ndarray | None, task: str, positive_label: Any
) -> tuple[float, float | None]:
    if task == "regression":
        return float(np.mean(preds.astype(float))), None
    share = float(np.mean(preds == positive_label))
    if proba is None:
        return share, None
    conf = np.maximum(proba, 1 - proba) if proba.ndim == 1 else proba.max(axis=1)
    return share, float(conf.mean())


def run_stress_test(
    adapter: PredictionAdapter,
    data: pd.DataFrame,
    config: StressTestConfig,
    oracle: Oracle | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    config.validate()
    if config.target not in data.columns:
        raise ValueError("evaluation data must contain the target column")
    base_rng = np.random.default_rng(config.seed)
    frame = (
        data
        if len(data) <= config.max_rows
        else data.sample(config.max_rows, random_state=int(base_rng.integers(2**31)))
    )
    frame = frame[frame[config.target].notna()].reset_index(drop=True)

    base_rep, base_preds, base_proba, base_lat = _evaluate(
        adapter, frame, frame[config.target], config.positive_label
    )
    assert base_rep is not None
    base_summary, base_conf = _prediction_summary(
        base_preds, base_proba, adapter.task, config.positive_label
    )
    baseline = {
        "metric": config.metric,
        "value": metric_value(base_rep, config.metric),
        "metrics": {k: v["value"] for k, v in base_rep["metrics"].items()},
        "prediction_summary": base_summary,
        "mean_confidence": base_conf,
        "latency_ms_per_row": base_lat,
        "rows": len(frame),
    }

    total = len(config.scenarios) * len(config.severities) * config.trials
    done, trials, cancelled = 0, [], False
    for s_idx, sc in enumerate(config.scenarios):
        spec = PERTURBATIONS[sc.perturbation]
        params = dict(sc.params)
        if sc.perturbation == "class_prevalence_shift":
            params.setdefault("target", config.target)
        for v_idx, sev in enumerate(config.severities):
            for t in range(config.trials):
                if should_cancel and should_cancel():
                    cancelled = True
                    break
                seed = int(
                    np.random.SeedSequence([config.seed, s_idx, v_idx, t]).generate_state(1)[0]
                )
                rng = np.random.default_rng(seed)
                err, rep, preds, proba, lat = None, None, np.array([]), None, 0.0
                labels_source = "original"
                try:
                    perturbed = apply_perturbation(
                        sc.perturbation, frame, sc.features, sev, rng, **params
                    )
                    y: Any = perturbed[config.target]
                    if spec.label_policy == "requires_oracle" and sev > 0:
                        if oracle is not None:
                            y = oracle(perturbed, np.random.default_rng(seed + 1))
                            labels_source = "oracle"
                        else:
                            y, labels_source = None, "unavailable"
                    rep, preds, proba, lat = _evaluate(adapter, perturbed, y, config.positive_label)
                except Exception as exc:  # recorded, never silently treated as success
                    err = f"{type(exc).__name__}: {exc}"
                    labels_source = "unavailable"
                summary, conf = (
                    (None, None)
                    if err
                    else _prediction_summary(preds, proba, adapter.task, config.positive_label)
                )
                trials.append(
                    TrialResult(
                        scenario=sc.key,
                        perturbation=sc.perturbation,
                        features=sc.features,
                        severity=sev,
                        trial=t,
                        seed=seed,
                        label_policy=spec.label_policy,
                        labels_source=labels_source,
                        metric=config.metric,
                        metric_value=metric_value(rep, config.metric) if rep else None,
                        metrics={k: v["value"] for k, v in rep["metrics"].items()} if rep else {},
                        prediction_shift=None if summary is None else summary - base_summary,
                        mean_confidence=conf,
                        latency_ms_per_row=lat,
                        rows=len(frame),
                        error=err,
                    )
                )
                done += 1
                if progress:
                    progress(done, total)
            if cancelled:
                break
        if cancelled:
            break

    return {
        "config": {**asdict(config), "scenarios": [asdict(s) for s in config.scenarios]},
        "baseline": baseline,
        "trials": [t.to_dict() for t in trials],
        "aggregates": aggregate_trials(trials, config, baseline["value"]),
        "completed_trials": len(trials),
        "planned_trials": total,
        "cancelled": cancelled,
    }


def _ci(values: list[float], level: float = 0.95) -> tuple[float | None, float | None]:
    if len(values) < 2:
        return None, None
    arr = np.asarray(values)
    sem = stats.sem(arr)
    if sem == 0 or not np.isfinite(sem):
        return float(arr.mean()), float(arr.mean())
    lo, hi = stats.t.interval(level, len(arr) - 1, loc=arr.mean(), scale=sem)
    return float(lo), float(hi)


def aggregate_trials(
    trials: list[TrialResult], config: StressTestConfig, baseline_value: float | None
) -> list[dict[str, Any]]:
    higher = HIGHER_IS_BETTER[config.metric]
    groups: dict[tuple[str, float], list[TrialResult]] = {}
    for t in trials:
        groups.setdefault((t.scenario, t.severity), []).append(t)
    out = []
    for (scenario, sev), ts in groups.items():
        vals = [t.metric_value for t in ts if t.metric_value is not None]
        mean = float(np.mean(vals)) if vals else None
        lo, hi = _ci(vals)
        if mean is None or baseline_value is None:
            abs_loss = rel_loss = None
        else:
            abs_loss = (baseline_value - mean) if higher else (mean - baseline_value)
            rel_loss = abs_loss / abs(baseline_value) if baseline_value else None
        passes = (
            None
            if mean is None
            else (mean >= config.min_acceptable if higher else mean <= config.min_acceptable)
        )
        shifts = [t.prediction_shift for t in ts if t.prediction_shift is not None]
        confs = [t.mean_confidence for t in ts if t.mean_confidence is not None]
        out.append(
            {
                "scenario": scenario,
                "severity": sev,
                "trials": len(ts),
                "measured_trials": len(vals),
                "failed_trials": sum(t.error is not None for t in ts),
                "labels_source": sorted({t.labels_source for t in ts}),
                "metric_mean": mean,
                "metric_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "ci95_low": lo,
                "ci95_high": hi,
                "absolute_loss": abs_loss,
                "relative_loss": rel_loss,
                "meets_requirement": passes,
                "prediction_shift_mean": float(np.mean(shifts)) if shifts else None,
                "mean_confidence": float(np.mean(confs)) if confs else None,
                "latency_ms_per_row": float(np.mean([t.latency_ms_per_row for t in ts])),
            }
        )
    out.sort(key=lambda r: (r["scenario"], r["severity"]))
    return out
