"""Long-running experiments: simulations, stress tests, benchmarks, forecasts,
explainability and retraining. Each POST queues a persistent experiment."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import DB, CurrentUser, OwnedProject
from app.core.errors import NotFoundError, ValidationFailed
from app.models import Experiment, MLModel, Project, StressTrialRecord, User
from app.repositories.scoped import (
    get_dataset_version,
    get_experiment,
    get_model,
    get_model_version,
    paginate,
)
from app.schemas.common import Page, PageParams
from app.schemas.operations import (
    BenchmarkRequest,
    ExperimentOut,
    ExplainRequest,
    ForecastRequest,
    SimulationRequest,
    StressTestRequest,
    TrainingRequest,
)
from app.workers.runner import create_experiment, dispatch, load_artifact, request_cancel
from ml_engine.benchmarking.arena import ArenaConfig, ArenaScenario
from ml_engine.models.training import ALGORITHMS
from ml_engine.simulation.perturbations import PERTURBATIONS
from ml_engine.stress_testing.runner import StressScenario, StressTestConfig

router = APIRouter(prefix="/projects/{project_id}", tags=["experiments"])


def _validate(check: Callable[[], None]) -> None:
    """Surface ML-engine configuration errors as 422 responses."""
    try:
        check()
    except ValueError as exc:
        raise ValidationFailed(str(exc)) from exc


def _queue(
    db: Session,
    project: Project,
    user: User,
    exp_type: str,
    config: dict[str, Any],
    seed: int,
    name: str,
    **refs: Any,
) -> Experiment:
    exp = create_experiment(db, project.id, user.id, exp_type, config, seed, name, **refs)
    db.commit()  # the worker must see the row before it starts
    dispatch(exp.id)
    db.refresh(exp)
    return exp


@router.post("/stress-tests", response_model=ExperimentOut, status_code=status.HTTP_202_ACCEPTED)
def stress_test(
    body: StressTestRequest, project: OwnedProject, user: CurrentUser, db: DB
) -> Experiment:
    mv = get_model_version(db, body.model_version_id, project.id)
    if mv.source != "internal":
        raise ValidationFailed("Stress tests need an executable internal model version")
    dv = get_dataset_version(db, body.dataset_version_id, project.id)
    cfg = body.model_dump(exclude={"seed", "name"})
    _validate(
        lambda: StressTestConfig(
            [StressScenario(s.perturbation, s.features, s.params) for s in body.scenarios],
            body.severities,
            body.metric,
            body.min_acceptable,
            body.trials,
        ).validate()
    )
    for s in body.scenarios:
        unknown = [f for f in s.features if f not in mv.features]
        if unknown:
            raise ValidationFailed(f"features not used by the model: {unknown}")
    return _queue(
        db,
        project,
        user,
        "stress_test",
        cfg,
        body.seed,
        body.name or "stress test",
        model_version_id=mv.id,
        dataset_version_id=dv.id,
    )


@router.post("/simulations", response_model=ExperimentOut, status_code=status.HTTP_202_ACCEPTED)
def simulate(
    body: SimulationRequest, project: OwnedProject, user: CurrentUser, db: DB
) -> Experiment:
    dv = get_dataset_version(db, body.dataset_version_id, project.id)
    if body.perturbation not in PERTURBATIONS:
        raise ValidationFailed(f"unknown perturbation {body.perturbation!r}")
    missing = [f for f in body.features if f not in dv.schema]
    if missing:
        raise ValidationFailed(f"features not in dataset: {missing}")
    if body.start >= dv.row_count:
        raise ValidationFailed("start must be smaller than the dataset row count")
    return _queue(
        db,
        project,
        user,
        "simulation",
        body.model_dump(exclude={"seed"}),
        body.seed,
        f"simulation {body.name}",
        dataset_version_id=dv.id,
    )


@router.post("/benchmarks", response_model=ExperimentOut, status_code=status.HTTP_202_ACCEPTED)
def benchmark(
    body: BenchmarkRequest, project: OwnedProject, user: CurrentUser, db: DB
) -> Experiment:
    cfg = body.model_dump(exclude={"name"})
    _validate(
        lambda: ArenaConfig(
            body.detectors,
            [ArenaScenario(**s.model_dump()) for s in body.scenarios],
            body.eval_seeds,
            body.tuning_seeds,
            body.window,
        ).validate()
    )
    if body.calibrate and not body.tuning_seeds:
        raise ValidationFailed("calibration requires tuning seeds")
    return _queue(db, project, user, "benchmark", cfg, 0, body.name or "detector arena")


@router.post("/forecasts", response_model=ExperimentOut, status_code=status.HTTP_202_ACCEPTED)
def forecast(body: ForecastRequest, project: OwnedProject, user: CurrentUser, db: DB) -> Experiment:
    if body.model_id:
        get_model(db, body.model_id, project.id)
    if not body.values and not body.feature:
        raise ValidationFailed("provide a feature (to use stored drift history) or values")
    return _queue(db, project, user, "forecast", body.model_dump(), 0, "drift forecast")


@router.post("/explainability", response_model=ExperimentOut, status_code=status.HTTP_202_ACCEPTED)
def explain(body: ExplainRequest, project: OwnedProject, user: CurrentUser, db: DB) -> Experiment:
    mv = get_model_version(db, body.model_version_id, project.id)
    if mv.source != "internal":
        raise ValidationFailed("Explanations need an executable internal model version")
    get_dataset_version(db, body.dataset_version_id, project.id)
    if body.current_dataset_version_id:
        get_dataset_version(db, body.current_dataset_version_id, project.id)
    return _queue(
        db,
        project,
        user,
        "explainability",
        body.model_dump(exclude={"seed"}),
        body.seed,
        "explainability",
        model_version_id=mv.id,
        dataset_version_id=body.dataset_version_id,
    )


@router.post("/retraining", response_model=ExperimentOut, status_code=status.HTTP_202_ACCEPTED)
def retrain(body: TrainingRequest, project: OwnedProject, user: CurrentUser, db: DB) -> Experiment:
    model = get_model(db, body.model_id, project.id)
    dv = get_dataset_version(db, body.dataset_version_id, project.id)
    spec = ALGORITHMS[body.algorithm]["task"]
    if (spec == "classification" and model.task == "regression") or (
        spec == "regression" and model.task != "regression"
    ):
        raise ValidationFailed(f"{body.algorithm} does not support {model.task}")
    missing = [c for c in [*body.features, body.target_column] if c not in dv.schema]
    if missing:
        raise ValidationFailed(f"columns not in dataset: {missing}")
    from app.models import ModelVersion

    if db.scalar(
        select(ModelVersion.id).where(
            ModelVersion.model_id == model.id, ModelVersion.version == body.version
        )
    ):
        raise ValidationFailed("this version label already exists for the model")
    if body.compare_with_version_id:
        old = get_model_version(db, body.compare_with_version_id, project.id)
        if old.model_id != model.id:
            raise ValidationFailed("comparison version belongs to another model")
    return _queue(
        db,
        project,
        user,
        "training",
        body.model_dump(exclude={"seed"}),
        body.seed,
        f"train {model.name} {body.version}",
        dataset_version_id=dv.id,
    )


@router.get("/experiments", response_model=Page[ExperimentOut])
def list_experiments(
    project: OwnedProject,
    db: DB,
    p: PageParams = Depends(),
    type: str | None = Query(None, max_length=30),
    status_: str | None = Query(None, alias="status", max_length=20),
) -> dict[str, Any]:
    stmt = select(Experiment).where(Experiment.project_id == project.id)
    if type:
        stmt = stmt.where(Experiment.type == type)
    if status_:
        stmt = stmt.where(Experiment.status == status_)
    return paginate(db, stmt, p.page, p.size, p.sort, Experiment)


@router.get("/experiments/{experiment_id}", response_model=ExperimentOut)
def get_one(experiment_id: int, project: OwnedProject, db: DB) -> Experiment:
    return get_experiment(db, experiment_id, project.id)


@router.get("/experiments/{experiment_id}/artifact")
def artifact(experiment_id: int, project: OwnedProject, db: DB) -> dict[str, Any]:
    exp = get_experiment(db, experiment_id, project.id)
    data = load_artifact(exp)
    if data is None:
        raise NotFoundError("This experiment has no stored results yet")
    return data


@router.get("/experiments/{experiment_id}/vulnerability-map")
def vulnerability_map(experiment_id: int, project: OwnedProject, db: DB) -> dict[str, Any]:
    exp = get_experiment(db, experiment_id, project.id)
    if exp.type != "stress_test":
        raise ValidationFailed("vulnerability maps come from stress-test experiments")
    data = load_artifact(exp)
    if data is None:
        raise NotFoundError("Stress test has not produced results yet")
    return data["vulnerability_map"]


@router.get("/experiments/{experiment_id}/cells")
def cell_trials(
    experiment_id: int,
    project: OwnedProject,
    db: DB,
    scenario: str = Query(..., max_length=200),
    severity: float = Query(...),
) -> list[dict[str, Any]]:
    """The individual trials behind one vulnerability-map cell."""
    get_experiment(db, experiment_id, project.id)
    rows = db.scalars(
        select(StressTrialRecord)
        .where(
            StressTrialRecord.experiment_id == experiment_id,
            StressTrialRecord.scenario == scenario,
            StressTrialRecord.severity == severity,
        )
        .order_by(StressTrialRecord.trial)
    )
    return [
        {
            "trial": r.trial,
            "seed": r.seed,
            "metric": r.metric,
            "value": r.metric_value,
            "labels_source": r.labels_source,
            "prediction_shift": r.prediction_shift,
            "latency_ms_per_row": r.latency_ms_per_row,
            "error": r.error,
        }
        for r in rows
    ]


@router.post("/experiments/{experiment_id}/cancel", response_model=ExperimentOut)
def cancel(experiment_id: int, project: OwnedProject, db: DB) -> Experiment:
    return request_cancel(db, get_experiment(db, experiment_id, project.id))


@router.get("/models/{model_id}/comparison")
def compare_versions(model_id: int, project: OwnedProject, db: DB) -> list[dict[str, Any]]:
    model: MLModel = get_model(db, model_id, project.id)
    from app.models import ModelVersion

    return [
        {
            "version_id": v.id,
            "version": v.version,
            "source": v.source,
            "active": v.id == model.active_version_id,
            "test_metrics": {k: m.get("value") for k, m in v.metrics.get("metrics", {}).items()},
            "train_rows": v.training_config.get("train_rows"),
            "algorithm": v.training_config.get("algorithm"),
            "created_at": v.created_at,
        }
        for v in db.scalars(
            select(ModelVersion).where(ModelVersion.model_id == model.id).order_by(ModelVersion.id)
        )
    ]
