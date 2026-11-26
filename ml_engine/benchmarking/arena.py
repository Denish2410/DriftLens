"""Detector Arena: benchmark drift detectors on streams with known drift locations.

Protocol
--------
* Synthetic univariate streams: N(0, 1) followed, at a known index, by a
  sudden or gradual mean shift of a given severity (in standard deviations).
  No-drift streams measure false alarms.
* Two-sample detectors compare a fixed reference window (the first
  ``window`` points) with consecutive non-overlapping windows; a detection is
  timestamped at the end of the flagging window. Streaming detectors consume
  the values one by one.
* A detection at or after the drift start (within ``tolerance`` points) is a
  true detection; earlier detections, or any detection on a no-drift stream,
  are false alarms.
* Optional calibration sets each score-based detector's threshold on *tuning*
  seeds (no-drift streams) to a target false-alarm level; evaluation always
  runs on disjoint held-out seeds.

Rankings are reported per scenario only; no detector is declared universally best.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ml_engine.drift.base import DecisionBasis
from ml_engine.drift.registry import DETECTORS, get_detector
from ml_engine.drift.streaming import STREAM_DETECTORS


@dataclass(frozen=True)
class ArenaScenario:
    name: str
    pattern: str = "sudden"  # sudden | gradual | none
    severity: float = 1.0  # mean shift in std units
    length: int = 3000
    drift_start: int = 1500
    duration: int = 500  # gradual transition length

    def generate(self, seed: int) -> tuple[np.ndarray, int | None]:
        rng = np.random.default_rng(seed)
        x = rng.normal(0, 1, self.length)
        if self.pattern == "none":
            return x, None
        if self.pattern == "sudden":
            x[self.drift_start :] += self.severity
        elif self.pattern == "gradual":
            ramp = np.clip((np.arange(self.length) - self.drift_start) / self.duration, 0, 1)
            x += (rng.random(self.length) < ramp) * self.severity
        else:
            raise ValueError(f"unknown pattern {self.pattern!r}")
        return x, self.drift_start


@dataclass
class ArenaConfig:
    detectors: list[str]
    scenarios: list[ArenaScenario]
    eval_seeds: list[int]
    tuning_seeds: list[int] = field(default_factory=list)
    window: int = 200
    tolerance: int = 1000
    calibrate: bool = False
    target_false_alarm: float = 0.05

    def validate(self) -> None:
        unknown = [d for d in self.detectors if d not in DETECTORS and d not in STREAM_DETECTORS]
        if unknown:
            raise ValueError(f"unknown detectors: {unknown}")
        if set(self.eval_seeds) & set(self.tuning_seeds):
            raise ValueError("tuning and evaluation seeds must be disjoint")
        if not self.eval_seeds:
            raise ValueError("at least one evaluation seed is required")
        if self.window < 20:
            raise ValueError("window must be >= 20")


def _windows(n: int, window: int) -> list[tuple[int, int]]:
    return [(s, s + window) for s in range(window, n - window + 1, window)]


def _two_sample_scores(
    name: str, x: np.ndarray, window: int, threshold: float | None
) -> tuple[list[int], list[float]]:
    det = get_detector(name, threshold=threshold) if threshold is not None else get_detector(name)
    ref = x[:window]
    hits, scores = [], []
    for s, e in _windows(len(x), window):
        r = det.detect(ref, x[s:e])
        scores.append(r.statistic if r.statistic is not None else np.nan)
        if r.drift_detected:
            hits.append(e - 1)
    return hits, scores


def _run_once(name: str, x: np.ndarray, window: int, threshold: float | None) -> dict[str, Any]:
    tracemalloc.start()
    start = time.perf_counter()
    if name in STREAM_DETECTORS:
        det = STREAM_DETECTORS[name]()
        stream = x if name != "ddm" else (np.abs(x) > 1.96).astype(float)  # error proxy
        hits = det.run(stream).detections
        hits = [h for h in hits if h >= window]  # same warm-up as window detectors
    else:
        hits, _ = _two_sample_scores(name, x, window, threshold)
    runtime = (time.perf_counter() - start) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"detections": hits, "runtime_ms": runtime, "peak_memory_kb": peak / 1024}


def _score(hits: list[int], drift_start: int | None, tolerance: int) -> dict[str, Any]:
    if drift_start is None:
        return {"detected": False, "false_alarms": len(hits), "delay": None, "missed": False}
    false = [h for h in hits if h < drift_start]
    true = [h for h in hits if drift_start <= h <= drift_start + tolerance]
    return {
        "detected": bool(true),
        "false_alarms": len(false),
        "delay": (true[0] - drift_start) if true else None,
        "missed": not true,
    }


def calibrate_thresholds(cfg: ArenaConfig, length: int) -> dict[str, float]:
    """Per score-based detector: the (1 - target) quantile of no-drift window scores."""
    out = {}
    null = ArenaScenario("calibration", "none", length=length)
    for name in cfg.detectors:
        if name in STREAM_DETECTORS:
            continue
        if DETECTORS[name].info.decision_basis != DecisionBasis.SCORE:
            continue
        scores: list[float] = []
        for seed in cfg.tuning_seeds:
            x, _ = null.generate(seed)
            scores.extend(_two_sample_scores(name, x, cfg.window, None)[1])
        finite = np.asarray([s for s in scores if np.isfinite(s)])
        if len(finite):
            out[name] = float(np.quantile(finite, 1 - cfg.target_false_alarm))
    return out


def run_arena(cfg: ArenaConfig) -> dict[str, Any]:
    cfg.validate()
    thresholds: dict[str, float] = {}
    if cfg.calibrate:
        if not cfg.tuning_seeds:
            raise ValueError("calibration requires tuning seeds")
        thresholds = calibrate_thresholds(cfg, max(s.length for s in cfg.scenarios))

    runs = []
    for sc in cfg.scenarios:
        for seed in cfg.eval_seeds:
            x, start = sc.generate(seed)
            for name in cfg.detectors:
                r = _run_once(name, x, cfg.window, thresholds.get(name))
                runs.append(
                    {
                        "scenario": sc.name,
                        "detector": name,
                        "seed": seed,
                        "drift_start": start,
                        **r,
                        **_score(r["detections"], start, cfg.tolerance),
                    }
                )

    summary = []
    for sc in cfg.scenarios:
        for name in cfg.detectors:
            rs = [r for r in runs if r["scenario"] == sc.name and r["detector"] == name]
            delays = [r["delay"] for r in rs if r["delay"] is not None]
            drift = sc.pattern != "none"
            summary.append(
                {
                    "scenario": sc.name,
                    "detector": name,
                    "runs": len(rs),
                    "detection_rate": float(np.mean([r["detected"] for r in rs]))
                    if drift
                    else None,
                    "missed": int(sum(r["missed"] for r in rs)) if drift else None,
                    "false_alarm_rate": float(np.mean([r["false_alarms"] > 0 for r in rs])),
                    "mean_false_alarms": float(np.mean([r["false_alarms"] for r in rs])),
                    "mean_delay": float(np.mean(delays)) if delays else None,
                    "median_delay": float(np.median(delays)) if delays else None,
                    "mean_runtime_ms": float(np.mean([r["runtime_ms"] for r in rs])),
                    "mean_peak_memory_kb": float(np.mean([r["peak_memory_kb"] for r in rs])),
                    "threshold_used": thresholds.get(name),
                }
            )

    rankings = {}
    for sc in cfg.scenarios:
        rows = [s for s in summary if s["scenario"] == sc.name]
        rows.sort(
            key=lambda s: (
                -(s["detection_rate"] or 0),
                s["false_alarm_rate"],
                s["mean_delay"] if s["mean_delay"] is not None else np.inf,
            )
        )
        rankings[sc.name] = [r["detector"] for r in rows]

    return {
        "config": {**asdict(cfg), "scenarios": [asdict(s) for s in cfg.scenarios]},
        "calibrated_thresholds": thresholds,
        "runs": runs,
        "summary": summary,
        "rankings_by_scenario": rankings,
        "note": "Rankings are specific to each synthetic scenario and seed set; they do not "
        "establish a universally best detector.",
    }
