"""Measure DriftLens engine performance and run a reference Detector Arena.

Usage:  python scripts/run_benchmarks.py [--quick] [--out results.json]

Prints Markdown tables with the measured numbers and the hardware they were
measured on. Nothing here is a target: every value comes from this run.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.benchmarking.arena import ArenaConfig, ArenaScenario, run_arena
from ml_engine.datasets.synthetic import make_churn
from ml_engine.drift.analysis import analyze_drift
from ml_engine.models.adapters import PipelineAdapter
from ml_engine.models.training import TrainingConfig, train_model
from ml_engine.stress_testing.runner import StressScenario, StressTestConfig, run_stress_test


def hardware() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
    }


def timed(fn, repeats: int = 3) -> float:  # type: ignore[no-untyped-def]
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def drift_runtime(rows: int, cols: int) -> float:
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(rows, cols)), columns=[f"f{i}" for i in range(cols)])
    cur = pd.DataFrame(rng.normal(0.1, 1, size=(rows, cols)), columns=ref.columns)
    return timed(lambda: analyze_drift(ref, cur))


def stress_runtime() -> dict[str, Any]:
    d = make_churn(5000, seed=0)
    m = train_model(
        d.frame,
        TrainingConfig(
            "binary_classification",
            d.target,
            d.features,
            d.categorical,
            algorithm="random_forest",
            params={"n_estimators": 100},
        ),
    )
    cfg = StressTestConfig(
        [
            StressScenario("gaussian_noise", ["tenure_months"]),
            StressScenario("missing_injection", ["contract"]),
            StressScenario("mean_shift", ["usage_hours"]),
        ],
        [0, 0.25, 0.5, 0.75, 1.0],
        "roc_auc",
        0.75,
        trials=3,
        target=d.target,
    )
    start = time.perf_counter()
    res = run_stress_test(PipelineAdapter(m), m.test_frame, cfg, oracle=d.oracle)
    return {
        "seconds": time.perf_counter() - start,
        "trials": res["completed_trials"],
        "rows": res["baseline"]["rows"],
        "latency_ms_per_row": res["baseline"]["latency_ms_per_row"],
        "baseline_roc_auc": res["baseline"]["value"],
    }


def arena(seeds: list[int]) -> dict[str, Any]:
    cfg = ArenaConfig(
        detectors=[
            "ks_test",
            "psi",
            "wasserstein",
            "jensen_shannon",
            "hellinger",
            "adwin",
            "page_hinkley",
        ],
        scenarios=[
            ArenaScenario("sudden_0.5sd", "sudden", 0.5),
            ArenaScenario("gradual_0.5sd", "gradual", 0.5, duration=600),
            ArenaScenario("sudden_0.25sd", "sudden", 0.25),
            ArenaScenario("no_drift", "none"),
        ],
        eval_seeds=seeds,
        tuning_seeds=[1000 + s for s in seeds],
        window=200,
        calibrate=True,
    )
    return run_arena(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    seeds = list(range(1, 6 if args.quick else 11))
    out: dict[str, Any] = {"hardware": hardware()}
    out["drift_runtime_s"] = {
        f"{r}x{c}": drift_runtime(r, c) for r, c in ((10_000, 10), (100_000, 10))
    }
    out["stress_test"] = stress_runtime()
    res = arena(seeds)
    out["arena_summary"] = res["summary"]
    out["arena_thresholds"] = res["calibrated_thresholds"]

    print(f"Hardware: {out['hardware']}\n")
    print("| Workload | Seconds |\n|---|---|")
    for k, v in out["drift_runtime_s"].items():
        print(f"| drift analysis {k} (3 numerical detectors + PCA) | {v:.2f} |")
    st = out["stress_test"]
    print(f"| stress test, {st['trials']} trials on {st['rows']} rows | {st['seconds']:.2f} |\n")
    print("| Scenario | Detector | Detection rate | False-alarm rate | Mean delay | Runtime ms |")
    print("|---|---|---|---|---|---|")
    for r in out["arena_summary"]:
        dr = "—" if r["detection_rate"] is None else f"{r['detection_rate']:.0%}"
        dl = "—" if r["mean_delay"] is None else f"{r['mean_delay']:.0f}"
        print(
            f"| {r['scenario']} | {r['detector']} | {dr} | {r['false_alarm_rate']:.0%} | {dl} | "
            f"{r['mean_runtime_ms']:.1f} |"
        )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
