"""Experiment handlers. Each receives a live session, the experiment row and a
context with progress/cancellation hooks, and returns (summary, artifact)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailed
from app.models import (
    Analysis,
    Dataset,
    DriftResultRecord,
    Experiment,
    MLModel,
    ModelVersion,
    Project,
    StressTrialRecord,
    VulnerabilityFinding,
)
from app.repositories.scoped import get_dataset_version, get_model, get_model_version
from app.services import datasets as ds
from app.services.datasets import _jsonable
from app.services.incidents import raise_incident
from app.services.registry import StoredPipelineAdapter, artifact_dir
from ml_engine.benchmarking.arena import ArenaConfig, ArenaScenario, run_arena
from ml_engine.datasets.synthetic import DEMOS
from ml_engine.explainability.attributions import (
    compare_attributions,
    permutation_feature_importance,
    shap_summary,
    shap_values,
)
from ml_engine.forecasting.drift_forecast import forecast_drift_metric
from ml_engine.models.adapters import PipelineAdapter, save_trusted_artifact
from ml_engine.models.training import TrainingConfig, train_model
from ml_engine.performance.metrics import classification_metrics, regression_metrics
from ml_engine.simulation.scenario import Scenario, run_scenario
from ml_engine.stress_testing.runner import StressScenario, StressTestConfig, run_stress_test
from ml_engine.vulnerability.heatmap import build_vulnerability_map


class Context:
    def __init__(self, progress: Callable[[float], None], cancelled: Callable[[], bool]) -> None:
        self.progress = progress
        self.cancelled = cancelled


Result = tuple[dict[str, Any], dict[str, Any] | None]


def _oracle_for(dv_lineage: dict[str, Any]) -> Any:
    demo = dv_lineage.get("demo")
    if demo in DEMOS:
        return DEMOS[demo](n=10, seed=0).oracle
    return None


def stress_test(db: Session, exp: Experiment, ctx: Context) -> Result:
    c = exp.config
    mv = get_model_version(db, c["model_version_id"], exp.project_id)
    model = db.get(MLModel, mv.model_id)
    assert model is not None
    dv = get_dataset_version(db, c["dataset_version_id"], exp.project_id)
    adapter = StoredPipelineAdapter(mv, model.task)
    frame = ds.load(dv)
    target = dv.target_column or mv.target_column
    if not target or target not in frame.columns:
        raise ValidationFailed("evaluation dataset needs the model's target column")
    cfg = StressTestConfig(
        scenarios=[
            StressScenario(s["perturbation"], s["features"], s.get("params", {}), s.get("label"))
            for s in c["scenarios"]
        ],
        severities=sorted(set(c["severities"])),
        metric=c["metric"],
        min_acceptable=c["min_acceptable"],
        trials=c["trials"],
        seed=exp.seed,
        target=target,
        positive_label=mv.training_config.get("positive_label", 1),
    )
    res = run_stress_test(
        adapter,
        frame,
        cfg,
        oracle=_oracle_for(dv.lineage),
        progress=lambda d, t: ctx.progress(d / t),
        should_cancel=ctx.cancelled,
    )
    res = _jsonable(res)
    vmap = _jsonable(build_vulnerability_map(res))
    for t in res["trials"]:
        db.add(
            StressTrialRecord(
                experiment_id=exp.id,
                scenario=t["scenario"],
                perturbation=t["perturbation"],
                severity=t["severity"],
                trial=t["trial"],
                seed=t["seed"],
                metric=t["metric"],
                metric_value=t["metric_value"],
                labels_source=t["labels_source"],
                prediction_shift=t["prediction_shift"],
                latency_ms_per_row=t["latency_ms_per_row"],
                error=t["error"],
            )
        )
    for rank, r in enumerate(vmap["scenario_ranking"], start=1):
        db.add(
            VulnerabilityFinding(
                experiment_id=exp.id,
                scenario=r["scenario"],
                features=r["features"],
                loss_auc=r["loss_auc"],
                worst_severity=r["worst_severity"],
                worst_loss=r["worst_loss"],
                boundary=vmap["boundaries"].get(r["scenario"], {}),
                rank=rank,
            )
        )
    failing = {
        k: b
        for k, b in vmap["boundaries"].items()
        if b["status"] in ("boundary_found", "fails_at_baseline")
    }
    if failing and not res["cancelled"]:
        project = db.get(Project, exp.project_id)
        assert project is not None
        raise_incident(
            db,
            project,
            "stress_test_failure",
            "medium",
            f"{model.name} {mv.version} violates {c['metric']}>={c['min_acceptable']} "
            f"under {len(failing)} stress scenario(s)",
            key=f"{mv.id}:{exp.id}",
            evidence={"boundaries": failing, "experiment_id": exp.id},
            model_id=model.id,
            experiment_id=exp.id,
        )
    summary = {
        "baseline": res["baseline"]["value"],
        "metric": c["metric"],
        "completed_trials": res["completed_trials"],
        "planned_trials": res["planned_trials"],
        "cancelled": res["cancelled"],
        "boundaries": {
            k: {"status": b["status"], "interval": b["boundary_interval"]}
            for k, b in vmap["boundaries"].items()
        },
        "worst_case": vmap["worst_case"],
    }
    return summary, {"result": res, "vulnerability_map": vmap}


def benchmark(db: Session, exp: Experiment, ctx: Context) -> Result:
    c = exp.config
    cfg = ArenaConfig(
        detectors=c["detectors"],
        scenarios=[ArenaScenario(**s) for s in c["scenarios"]],
        eval_seeds=c["eval_seeds"],
        tuning_seeds=c.get("tuning_seeds", []),
        window=c["window"],
        calibrate=c["calibrate"],
        target_false_alarm=c["target_false_alarm"],
    )
    res = _jsonable(run_arena(cfg))
    ctx.progress(1.0)
    return {
        "rankings_by_scenario": res["rankings_by_scenario"],
        "calibrated_thresholds": res["calibrated_thresholds"],
        "note": res["note"],
    }, res


def forecast(db: Session, exp: Experiment, ctx: Context) -> Result:
    c = exp.config
    history = c.get("values")
    source = "provided"
    if not history:
        if not c.get("feature"):
            raise ValidationFailed("provide values or a feature to build the drift history")
        rows = db.execute(
            select(DriftResultRecord.statistic, Analysis.created_at)
            .join(Analysis, Analysis.id == DriftResultRecord.analysis_id)
            .where(
                Analysis.project_id == exp.project_id,
                DriftResultRecord.feature == c["feature"],
                DriftResultRecord.detector == c["detector"],
                DriftResultRecord.statistic.is_not(None),
            )
            .order_by(Analysis.created_at)
        ).all()
        history = [float(r[0]) for r in rows]
        source = f"{len(history)} stored {c['detector']} results for '{c['feature']}'"
    res = _jsonable(forecast_drift_metric(history, c["horizon"], c.get("threshold")))
    res["history"] = history
    res["history_source"] = source
    crossing = res.get("threshold_crossing") or {}
    if res.get("available") and crossing.get("expected_step") and not crossing.get("already_above"):
        project = db.get(Project, exp.project_id)
        assert project is not None
        raise_incident(
            db,
            project,
            "forecasted_threshold_risk",
            "low",
            f"Drift metric forecast to cross {c.get('threshold')} in "
            f"{crossing['expected_step']} step(s)",
            key=f"{c.get('feature')}:{c['detector']}",
            evidence={"experiment_id": exp.id, "crossing": crossing},
            model_id=c.get("model_id"),
            experiment_id=exp.id,
        )
    ctx.progress(1.0)
    return {
        k: res.get(k)
        for k in (
            "available",
            "method",
            "beats_naive",
            "threshold_crossing",
            "history_length",
            "reason",
        )
    }, res


def training(db: Session, exp: Experiment, ctx: Context) -> Result:
    c = exp.config
    model = get_model(db, c["model_id"], exp.project_id)
    dv = get_dataset_version(db, c["dataset_version_id"], exp.project_id)
    if model.task == "multiclass_classification" and c["algorithm"] == "ridge":
        raise ValidationFailed("ridge is regression-only")
    frame = ds.load(dv)
    cfg = TrainingConfig(
        task=model.task,
        target=c["target_column"],
        features=c["features"],  # type: ignore[arg-type]
        categorical=c["categorical_features"],
        algorithm=c["algorithm"],
        params=c["params"],
        seed=exp.seed,
        test_size=c["test_size"],
        timestamp_column=c.get("timestamp_column"),
    )
    trained = train_model(frame, cfg)
    ctx.progress(0.6)
    path, digest = save_trusted_artifact(
        trained, artifact_dir(exp.project_id), f"model{model.id}_exp{exp.id}"
    )
    from app.services.storage import storage_root

    rel = str(path.resolve().relative_to(storage_root()))
    metrics = _jsonable(trained.test_metrics)
    mv = ModelVersion(
        model_id=model.id,
        version=c["version"],
        source="internal",
        features=c["features"],
        categorical_features=c["categorical_features"],
        target_column=c["target_column"],
        artifact_path=rel,
        artifact_sha256=digest,
        training_config={
            **c,
            "seed": exp.seed,
            "classes": _jsonable(trained.classes),
            "positive_label": 1,
            "train_rows": trained.train_rows,
            "test_rows": trained.test_rows,
            "dataset_sha256": dv.sha256,
        },
        metrics=metrics,
        environment=trained.environment,
        reference_dataset_version_id=dv.id,
        parent_version_id=c.get("compare_with_version_id"),
        notes=f"Trained by experiment {exp.id}; not promoted automatically.",
    )
    db.add(mv)
    db.flush()
    comparison = None
    if c.get("compare_with_version_id"):
        old = get_model_version(db, c["compare_with_version_id"], exp.project_id)
        if old.source == "internal":
            old_adapter = StoredPipelineAdapter(old, model.task)
            test = trained.test_frame
            new_adapter = PipelineAdapter(trained)
            if model.task == "regression":
                old_rep = regression_metrics(test[cfg.target], old_adapter.predict(test))
                new_rep = regression_metrics(test[cfg.target], new_adapter.predict(test))
            else:
                old_rep = classification_metrics(
                    test[cfg.target], old_adapter.predict(test), old_adapter.predict_proba(test)
                )
                new_rep = classification_metrics(
                    test[cfg.target], new_adapter.predict(test), new_adapter.predict_proba(test)
                )
            comparison = _jsonable(
                {
                    "evaluated_on": "candidate held-out test split",
                    "rows": len(test),
                    "previous_version_id": old.id,
                    "previous": old_rep["metrics"],
                    "candidate": new_rep["metrics"],
                }
            )
        else:
            comparison = {"unavailable": "previous version is metadata-only"}
    ctx.progress(1.0)
    summary = {
        "model_version_id": mv.id,
        "version": mv.version,
        "artifact_sha256": digest,
        "test_metrics": {k: v["value"] for k, v in metrics["metrics"].items()},
        "promoted": False,
        "comparison": comparison,
    }
    exp.model_version_id = mv.id
    return summary, {"metrics": metrics, "comparison": comparison}


def explainability(db: Session, exp: Experiment, ctx: Context) -> Result:
    c = exp.config
    mv = get_model_version(db, c["model_version_id"], exp.project_id)
    model = db.get(MLModel, mv.model_id)
    assert model is not None
    adapter = StoredPipelineAdapter(mv, model.task)
    dv = get_dataset_version(db, c["dataset_version_id"], exp.project_id)
    frame = ds.load(dv)
    target = dv.target_column or mv.target_column
    out: dict[str, Any] = {}
    if target and target in frame.columns:
        out["permutation_importance"] = permutation_feature_importance(
            adapter, frame, target, seed=exp.seed
        )  # type: ignore[arg-type]
    ctx.progress(0.4)
    if model.task != "multiclass_classification":
        ref_sv = shap_values(adapter, frame, frame, max_rows=c["max_rows"], seed=exp.seed)  # type: ignore[arg-type]
        out["shap_reference"] = shap_summary(ref_sv)
        out["shap_local_examples"] = [
            {
                "row": i,
                "base_value": float(ref_sv["base_values"][i]),
                "contributions": [
                    {"feature": f, "shap": float(v)}
                    for f, v in zip(ref_sv["features"], ref_sv["values"][i], strict=True)
                ],
            }
            for i in range(min(5, ref_sv["sample_size"]))
        ]
        if c.get("current_dataset_version_id"):
            cur = ds.load(get_dataset_version(db, c["current_dataset_version_id"], exp.project_id))
            cur_sv = shap_values(adapter, cur, frame, max_rows=c["max_rows"], seed=exp.seed)  # type: ignore[arg-type]
            out["shap_current"] = shap_summary(cur_sv)
            out["attribution_shift"] = compare_attributions(ref_sv, cur_sv)
    else:
        out["shap_note"] = "SHAP summaries are available for binary classifiers and regressors."
    ctx.progress(1.0)
    out = _jsonable(out)
    top = (out.get("permutation_importance") or {}).get("features", [])[:5]
    return {
        "top_features": [t["feature"] for t in top],
        "sample_size": (out.get("shap_reference") or {}).get("sample_size"),
    }, out


def simulation(db: Session, exp: Experiment, ctx: Context) -> Result:
    c = exp.config
    src = get_dataset_version(db, c["dataset_version_id"], exp.project_id)
    frame = ds.load(src)
    scenario = Scenario(
        name=c["name"],
        perturbation=c["perturbation"],
        features=c["features"],
        severity=c["severity"],
        seed=exp.seed,
        pattern=c["pattern"],
        start=c["start"],
        duration=c["duration"],
        period=c["period"],
        params=c.get("params", {}),
    )
    res = run_scenario(
        frame, scenario, source_ref=f"dataset_version:{src.id}", target=src.target_column
    )
    meta = _jsonable(res.metadata)
    dataset = Dataset(
        project_id=exp.project_id,
        name=f"{c['name']}-exp{exp.id}",
        role="current",
        description=f"Simulated from dataset version {src.id} ({c['perturbation']})",
    )
    db.add(dataset)
    db.flush()
    roles = {
        k: getattr(src, k)
        for k in ("target_column", "prediction_column", "probability_column", "timestamp_column")
    }
    roles["excluded_columns"] = list(src.excluded_columns)
    dv = ds.create_version_from_frame(
        db,
        dataset,
        res.generated,
        f"{c['name']}.csv",
        roles,
        "simulation",
        {**src.lineage, "simulation": meta, "parent_dataset_version_id": src.id},
    )
    ctx.progress(1.0)
    exp.dataset_version_id = src.id
    return {
        "generated_dataset_version_id": dv.id,
        "label_policy": meta["label_policy"],
        "ground_truth": meta["ground_truth"],
        "generated_checksum": meta["generated_dataset"]["checksum"],
    }, meta


HANDLERS: dict[str, Callable[[Session, Experiment, Context], Result]] = {
    "stress_test": stress_test,
    "benchmark": benchmark,
    "forecast": forecast,
    "training": training,
    "explainability": explainability,
    "simulation": simulation,
}
RETRYABLE = {"benchmark", "forecast"}  # deterministic, side-effect-free beyond their own rows

__all__ = ["HANDLERS", "RETRYABLE", "Context", "np"]
