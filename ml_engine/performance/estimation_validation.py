"""Validate label-free accuracy estimates against measured accuracy on demo data.

For each demo dataset and model: train on one sample, build a calibration
profile from the model's held-out test split (fit/validation halves inside),
then generate *production* batches under controlled scenarios, estimate accuracy
without labels and compare with the accuracy measured from the generators'
ground-truth labels. Everything is seeded and every number is computed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.datasets.synthetic import SyntheticDataset, fraud_oracle, make_churn, make_fraud
from ml_engine.models.adapters import PipelineAdapter
from ml_engine.models.training import TrainingConfig, train_model
from ml_engine.performance.calibration import build_calibration_profile
from ml_engine.performance.estimation import compare_with_measured, estimate_accuracy
from ml_engine.simulation.perturbations import apply_perturbation

Scenario = Callable[[SyntheticDataset, np.random.Generator], pd.DataFrame]


@dataclass(frozen=True)
class ValidationScenario:
    name: str
    description: str
    build: Scenario


def _fresh(d: SyntheticDataset, rng: np.random.Generator, n: int) -> pd.DataFrame:
    gen = make_churn if d.name == "customer_churn" else make_fraud
    return gen(n, seed=int(rng.integers(1_000_000))).frame


def _same(d: SyntheticDataset, rng: np.random.Generator) -> pd.DataFrame:
    return _fresh(d, rng, 6000)


def _covariate(d: SyntheticDataset, rng: np.random.Generator) -> pd.DataFrame:
    feat = "tenure_months" if d.name == "customer_churn" else "amount"
    frame = apply_perturbation("mean_shift", _fresh(d, rng, 6000), [feat], 0.4, rng)
    frame[feat] = frame[feat].clip(lower=0)
    frame[d.target] = d.oracle(frame, rng)  # relabel: inputs describe a new population
    return frame


def _missing(d: SyntheticDataset, rng: np.random.Generator) -> pd.DataFrame:
    feats = d.features[:2]
    return apply_perturbation("missing_injection", _fresh(d, rng, 6000), feats, 0.6, rng)


def _prevalence(d: SyntheticDataset, rng: np.random.Generator) -> pd.DataFrame:
    frame = _fresh(d, rng, 12000)
    base = frame[d.target].mean()
    return apply_perturbation(
        "class_prevalence_shift",
        frame,
        [],
        1.0,
        rng,
        target=d.target,
        max_prevalence=min(0.6, base * 2.5),
    )


def _concept(d: SyntheticDataset, rng: np.random.Generator) -> pd.DataFrame:
    frame = _fresh(d, rng, 6000)
    if d.name == "fraud_detection":
        frame[d.target] = fraud_oracle(frame, rng, concept=1)
    else:  # churn: contract no longer protects customers
        swapped = frame.assign(
            contract=frame["contract"].map(
                {"month_to_month": "two_year", "two_year": "month_to_month", "one_year": "one_year"}
            )
        )
        frame[d.target] = d.oracle(swapped, rng)
    return frame


SCENARIOS = [
    ValidationScenario("same_distribution", "fresh sample from the training distribution", _same),
    ValidationScenario(
        "covariate_shift", "mean shift of one key feature, oracle labels", _covariate
    ),
    ValidationScenario("missing_values", "60% missing values in two features", _missing),
    ValidationScenario("prevalence_shift", "positives resampled to ~2.5x base rate", _prevalence),
    ValidationScenario("concept_drift", "labelling rule changed, inputs unchanged", _concept),
]


def run_validation(
    seed: int = 0,
    algorithms: tuple[str, ...] = ("logistic_regression", "random_forest"),
    train_rows: int = 8000,
) -> list[dict[str, Any]]:
    results = []
    for ds_name, gen in (("customer_churn", make_churn), ("fraud_detection", make_fraud)):
        data = gen(train_rows, seed=seed)
        for algo in algorithms:
            params = {"n_estimators": 200} if algo == "random_forest" else {}
            model = train_model(
                data.frame,
                TrainingConfig(
                    "binary_classification",
                    data.target,
                    data.features,
                    data.categorical,
                    algorithm=algo,
                    params=params,
                    seed=seed,
                    test_size=0.4,
                ),
            )
            adapter = PipelineAdapter(model)
            ref = model.test_frame
            prof = build_calibration_profile(
                adapter.predict_proba(ref), ref[data.target], method="auto", seed=seed
            )
            for sc in SCENARIOS:
                rng = np.random.default_rng([seed, len(results)])
                prod = sc.build(data, rng)
                p = adapter.predict_proba(prod)
                est = estimate_accuracy(p, prof)
                cmp = compare_with_measured(est, p, prod[data.target], 0.5)
                results.append(
                    {
                        "dataset": ds_name,
                        "algorithm": algo,
                        "scenario": sc.name,
                        "calibration": prof["calibrator"]["method"],
                        "quality": prof["quality"],
                        "validation_ece": prof["validation"]["calibrated"]["ece"],
                        "n": est.get("n"),
                        "estimated": est.get("value"),
                        "measured": cmp.get("measured"),
                        "error": cmp.get("error"),
                        "within_interval": cmp.get("within_interval"),
                        "warnings": len(est.get("warnings", [])),
                        "warned_shift": any(
                            ("shift" in w.lower() or "label" in w.lower())
                            for w in est.get("warnings", [])
                        ),
                    }
                )
    return results
