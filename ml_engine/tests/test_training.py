import numpy as np
import pandas as pd
import pytest

from ml_engine.datasets.synthetic import make_churn, make_house_prices
from ml_engine.models.adapters import PipelineAdapter, load_trusted_artifact, save_trusted_artifact
from ml_engine.models.training import TrainingConfig, split_frame, train_model
from ml_engine.performance.metrics import metric_value


@pytest.fixture(scope="module")
def churn():
    return make_churn(3000, seed=0)


@pytest.fixture(scope="module")
def churn_model(churn):
    cfg = TrainingConfig(
        "binary_classification",
        churn.target,
        churn.features,
        churn.categorical,
        algorithm="logistic_regression",
        seed=0,
    )
    return train_model(churn.frame, cfg)


def test_trained_classifier_beats_chance(churn_model):
    assert metric_value(churn_model.test_metrics, "roc_auc") > 0.7
    assert churn_model.test_rows == 750


@pytest.mark.parametrize("algo", ["random_forest", "gradient_boosting", "xgboost"])
def test_tree_algorithms_train(churn, algo):
    cfg = TrainingConfig(
        "binary_classification",
        churn.target,
        churn.features,
        churn.categorical,
        algorithm=algo,
        params={"n_estimators": 30},
        seed=0,
    )
    assert metric_value(train_model(churn.frame, cfg).test_metrics, "roc_auc") > 0.65


def test_regression_training():
    d = make_house_prices(2000, seed=0)
    for algo in ("ridge", "random_forest"):
        cfg = TrainingConfig(
            "regression",
            d.target,
            d.features,
            d.categorical,
            algorithm=algo,
            params={"n_estimators": 50} if algo == "random_forest" else {},
        )
        assert metric_value(train_model(d.frame, cfg).test_metrics, "r2") > 0.6


def test_training_is_deterministic(churn):
    cfg = TrainingConfig(
        "binary_classification",
        churn.target,
        churn.features,
        churn.categorical,
        algorithm="random_forest",
        params={"n_estimators": 20},
        seed=5,
    )
    a, b = train_model(churn.frame, cfg), train_model(churn.frame, cfg)
    np.testing.assert_array_equal(
        PipelineAdapter(a).predict_proba(churn.frame), PipelineAdapter(b).predict_proba(churn.frame)
    )


def test_time_aware_split_trains_on_past(churn):
    df = churn.frame.assign(ts=pd.date_range("2025-01-01", periods=len(churn.frame), freq="h"))
    cfg = TrainingConfig(
        "binary_classification",
        churn.target,
        churn.features,
        churn.categorical,
        timestamp_column="ts",
    )
    train, test = split_frame(df.sample(frac=1, random_state=0), cfg)
    assert train["ts"].max() < test["ts"].min()


def test_leakage_and_validation_guards(churn):
    with pytest.raises(ValueError, match="leakage"):
        train_model(
            churn.frame,
            TrainingConfig("binary_classification", churn.target, [*churn.features, churn.target]),
        )
    with pytest.raises(ValueError, match="unsupported"):
        train_model(
            churn.frame,
            TrainingConfig(
                "binary_classification", churn.target, churn.features, algorithm="magic"
            ),
        )
    with pytest.raises(ValueError, match="does not support"):
        train_model(
            churn.frame,
            TrainingConfig(
                "regression", churn.target, ["tenure_months"], algorithm="logistic_regression"
            ),
        )


def test_adapter_handles_missing_and_unseen_values(churn_model, churn):
    frame = churn.frame.head(50).copy()
    frame.loc[:10, "tenure_months"] = np.nan
    frame.loc[:10, "contract"] = "lifetime"
    proba = PipelineAdapter(churn_model).predict_proba(frame)
    assert proba.shape == (50,) and np.all((proba >= 0) & (proba <= 1))


def test_adapter_rejects_missing_features(churn_model, churn):
    with pytest.raises(ValueError, match="missing model features"):
        PipelineAdapter(churn_model).predict(churn.frame.drop(columns="contract"))


def test_artifact_checksum_and_path_verification(churn_model, tmp_path):
    path, digest = save_trusted_artifact(churn_model, tmp_path / "models", "m1")
    assert digest == churn_model.checksum()
    assert load_trusted_artifact(path, digest, tmp_path) is not None
    with pytest.raises(PermissionError, match="checksum"):
        load_trusted_artifact(path, "0" * 64, tmp_path)
    with pytest.raises(PermissionError, match="escapes"):
        load_trusted_artifact(path, digest, tmp_path / "other")
