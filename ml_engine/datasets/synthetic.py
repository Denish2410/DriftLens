"""Reproducible synthetic datasets for the three DriftLens demos.

Each generator is fully determined by its seed and exposes a ground-truth
labelling *oracle* (the function that produced the labels). The oracle lets
stress tests relabel perturbed inputs honestly instead of reusing labels that
a perturbation has invalidated.

All data is synthetic; no personal or licensed data is involved.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SyntheticDataset:
    name: str
    task: str  # binary_classification | regression
    frame: pd.DataFrame
    target: str
    features: list[str]
    categorical: list[str]
    oracle: Callable[[pd.DataFrame, np.random.Generator], np.ndarray]
    seed: int
    description: str


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- churn
CHURN_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "usage_hours",
    "contract",
    "payment_method",
]


def _churn_logit(df: pd.DataFrame) -> np.ndarray:
    contract = (
        df["contract"]
        .astype(str)
        .map({"month_to_month": 1.2, "one_year": -0.3, "two_year": -1.4})
        .fillna(0.0)
    )
    payment = (df["payment_method"].astype(str) == "electronic_check").astype(float) * 0.5
    return (
        -1.0
        - 0.045 * df["tenure_months"].fillna(df["tenure_months"].median())
        + 0.025 * (df["monthly_charges"].fillna(70) - 70)
        + 0.35 * df["support_tickets"].fillna(0)
        - 0.03 * (df["usage_hours"].fillna(40) - 40)
        + contract
        + payment
    ).to_numpy(float)


def churn_oracle(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(df)) < _sigmoid(_churn_logit(df))).astype(int)


def make_churn(n: int = 5000, seed: int = 0) -> SyntheticDataset:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "tenure_months": rng.gamma(2.0, 14.0, n).clip(0, 72).round(),
            "monthly_charges": rng.normal(70, 25, n).clip(15, 150).round(2),
            "support_tickets": rng.poisson(1.2, n).astype(float),
            "usage_hours": rng.normal(40, 12, n).clip(0, None).round(1),
            "contract": rng.choice(
                ["month_to_month", "one_year", "two_year"], n, p=[0.55, 0.25, 0.2]
            ),
            "payment_method": rng.choice(
                ["electronic_check", "card", "bank_transfer"], n, p=[0.35, 0.4, 0.25]
            ),
        }
    )
    df["churned"] = churn_oracle(df, rng)
    return SyntheticDataset(
        "customer_churn",
        "binary_classification",
        df,
        "churned",
        CHURN_FEATURES,
        ["contract", "payment_method"],
        churn_oracle,
        seed,
        "Synthetic telecom churn with a known logistic ground truth.",
    )


# ---------------------------------------------------------------- house prices
HOUSE_FEATURES = ["area_sqft", "bedrooms", "age_years", "distance_km", "lot_size", "neighbourhood"]
_NEIGHBOURHOOD_PREMIUM = {"central": 90_000, "suburb": 20_000, "rural": -40_000}


def house_oracle(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    prem = df["neighbourhood"].astype(str).map(_NEIGHBOURHOOD_PREMIUM).fillna(0.0)
    price = (
        50_000
        + 140 * df["area_sqft"].fillna(1500)
        + 12_000 * df["bedrooms"].fillna(3)
        - 900 * df["age_years"].fillna(20)
        - 3_500 * df["distance_km"].fillna(10)
        + 8 * df["lot_size"].fillna(5000)
        + prem
    ).to_numpy(float)
    return price + rng.normal(0, 25_000, len(df))


def make_house_prices(n: int = 4000, seed: int = 0) -> SyntheticDataset:
    rng = np.random.default_rng(seed)
    area = rng.normal(1600, 450, n).clip(400, 5000).round()
    df = pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": np.clip(np.round(area / 550 + rng.normal(0, 0.7, n)), 1, 8),
            "age_years": rng.gamma(2.0, 12.0, n).clip(0, 120).round(),
            "distance_km": rng.gamma(2.0, 6.0, n).clip(0.2, 80).round(1),
            "lot_size": rng.lognormal(8.4, 0.4, n).round(),
            "neighbourhood": rng.choice(list(_NEIGHBOURHOOD_PREMIUM), n, p=[0.25, 0.55, 0.2]),
        }
    )
    df["price"] = house_oracle(df, rng).round(-2)
    return SyntheticDataset(
        "house_prices",
        "regression",
        df,
        "price",
        HOUSE_FEATURES,
        ["neighbourhood"],
        house_oracle,
        seed,
        "Synthetic house prices from a known linear model plus noise.",
    )


# ---------------------------------------------------------------- fraud
FRAUD_FEATURES = [
    "amount",
    "hour",
    "merchant_risk",
    "distance_from_home",
    "txn_last_24h",
    "channel",
]


def fraud_logit(df: pd.DataFrame, concept: int = 0) -> np.ndarray:
    """``concept`` 0 = original fraud pattern, 1 = fraudsters change tactics."""
    amount = np.log1p(df["amount"].fillna(50).to_numpy(float))
    night = ((df["hour"].fillna(12) < 6) | (df["hour"].fillna(12) > 22)).to_numpy(float)
    online = (df["channel"].astype(str) == "online").to_numpy(float)
    risk = df["merchant_risk"].fillna(0.2).to_numpy(float)
    dist = np.log1p(df["distance_from_home"].fillna(5).to_numpy(float))
    velocity = df["txn_last_24h"].fillna(2).to_numpy(float)
    if concept == 0:
        return -8.2 + 0.55 * amount + 1.4 * night + 2.2 * risk + 0.45 * dist + 0.08 * velocity
    # New tactic: many small online transactions; amount and night lose predictive power.
    return -5.3 - 0.2 * amount + 0.2 * night + 1.0 * risk + 1.8 * online + 0.35 * velocity


def fraud_oracle(df: pd.DataFrame, rng: np.random.Generator, concept: int = 0) -> np.ndarray:
    return (rng.random(len(df)) < _sigmoid(fraud_logit(df, concept))).astype(int)


def make_fraud(n: int = 20000, seed: int = 0, concept: int = 0) -> SyntheticDataset:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "amount": rng.lognormal(3.6, 1.1, n).round(2),
            "hour": rng.integers(0, 24, n).astype(float),
            "merchant_risk": rng.beta(2, 6, n).round(3),
            "distance_from_home": rng.gamma(1.5, 8, n).round(1),
            "txn_last_24h": rng.poisson(3, n).astype(float),
            "channel": rng.choice(["pos", "online", "atm"], n, p=[0.55, 0.38, 0.07]),
        }
    )
    df["is_fraud"] = fraud_oracle(df, rng, concept)

    def oracle(frame: pd.DataFrame, r: np.random.Generator) -> np.ndarray:
        return fraud_oracle(frame, r, concept)

    return SyntheticDataset(
        "fraud_detection",
        "binary_classification",
        df,
        "is_fraud",
        FRAUD_FEATURES,
        ["channel"],
        oracle,
        seed,
        f"Synthetic imbalanced card fraud (concept {concept}).",
    )


DEMOS = {
    "customer_churn": make_churn,
    "house_prices": make_house_prices,
    "fraud_detection": make_fraud,
}
