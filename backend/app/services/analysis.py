"""Synchronous analyses (drift, data quality, performance, prediction drift).

Results are persisted as an ``Analysis`` header plus normalised rows, and
incidents/recommendations are raised from the actual findings.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailed
from app.models import (
    Analysis,
    DataQualityIssueRecord,
    DatasetVersion,
    DriftResultRecord,
    MLModel,
    ModelVersion,
    PerformanceMetricRecord,
    Project,
    RecommendationRecord,
)
from app.services import datasets as ds
from app.services.datasets import _jsonable
from app.services.incidents import raise_incident
from ml_engine.drift.analysis import DriftAnalysisConfig, analyze_drift
from ml_engine.drift.registry import DETECTORS
from ml_engine.performance.monitoring import (
    EvalColumns,
    compare_to_reference,
    evaluate_frame,
    subgroup_performance,
    windowed_performance,
)
from ml_engine.performance.prediction_drift import (
    classification_prediction_drift,
    regression_prediction_drift,
)
from ml_engine.quality.checks import check_quality
from ml_engine.recommendations.engine import Evidence, recommend


def _store_recommendations(
    db: Session, project: Project, evidence: Evidence, analysis_ids: list[int], model_id: int | None
) -> list[dict[str, Any]]:
    recs = recommend(evidence)
    for r in recs:
        db.add(
            RecommendationRecord(
                project_id=project.id,
                model_id=model_id,
                type=r["type"],
                severity=r["severity"],
                title=r["title"],
                payload=r,
                source_analysis_ids=analysis_ids,
            )
        )
    return recs


def run_drift(
    db: Session,
    project: Project,
    ref: DatasetVersion,
    cur: DatasetVersion,
    req: dict[str, Any],
    model: MLModel | None = None,
) -> Analysis:
    for name in [
        *req["numerical_detectors"],
        *req["categorical_detectors"],
        *req["multivariate_detectors"],
    ]:
        if name not in DETECTORS:
            raise ValidationFailed(f"Unknown detector {name!r}")
    ref_df, cur_df = ds.load(ref), ds.load(cur)
    features = req.get("features") or [f for f in ds.feature_columns(ref) if f in cur_df.columns]
    missing = [f for f in features if f not in ref_df.columns]
    if missing:
        raise ValidationFailed(f"features not in reference dataset: {missing}")
    cfg = DriftAnalysisConfig(
        numerical_detectors=tuple(req["numerical_detectors"]),
        categorical_detectors=tuple(req["categorical_detectors"]),
        multivariate_detectors=tuple(req["multivariate_detectors"]),
        thresholds=req.get("thresholds", {}),
        correction=req["correction"],
        vote=req["vote"],
    )
    report = analyze_drift(ref_df, cur_df, features, cfg).to_dict()
    report = _jsonable(report)
    analysis = Analysis(
        project_id=project.id,
        kind="drift",
        reference_dataset_version_id=ref.id,
        current_dataset_version_id=cur.id,
        config=_jsonable(req),
        summary=report["summary"],
        result=report,
        duration_ms=report["summary"]["duration_ms"],
    )
    db.add(analysis)
    db.flush()
    for f in report["features"]:
        for r in f["results"]:
            db.add(
                DriftResultRecord(
                    analysis_id=analysis.id,
                    feature=f["feature"],
                    detector=r["detector"],
                    detector_version=r["detector_version"],
                    statistic=r["statistic"],
                    p_value=r["p_value"],
                    threshold=r["threshold"],
                    effect_size=r["effect_size"],
                    drift_detected=r["drift_detected"],
                    status=r["status"],
                    reference_size=r["reference_size"],
                    current_size=r["current_size"],
                )
            )
    drifted = report["summary"]["drifted_features"]
    share = report["summary"]["share_drifted"]
    threshold = float(project.alert_settings.get("drift_share_threshold", 0.3))
    if drifted and share >= threshold:
        raise_incident(
            db,
            project,
            "data_drift",
            "high" if share >= 0.5 else "medium",
            f"Data drift in {len(drifted)} feature(s)",
            key=f"{ref.id}:{','.join(sorted(drifted))}",
            evidence={
                "drifted_features": drifted,
                "share_drifted": share,
                "analysis_id": analysis.id,
            },
            model_id=model.id if model else None,
            analysis_id=analysis.id,
        )
    _store_recommendations(
        db,
        project,
        Evidence(drifted_features=drifted, share_drifted=share),
        [analysis.id],
        model.id if model else None,
    )
    return analysis


def run_quality(
    db: Session, project: Project, ref: DatasetVersion, cur: DatasetVersion, req: dict[str, Any]
) -> Analysis:
    start = time.perf_counter()
    report = _jsonable(
        check_quality(
            ds.load(ref),
            ds.load(cur),
            schema=ref.schema,
            timestamp_column=cur.timestamp_column,
            max_missing_increase=req["max_missing_increase"],
            max_outlier_rate=req["max_outlier_rate"],
            max_age_hours=req.get("max_age_hours"),
        )
    )
    summary = {k: report[k] for k in ("passed", "issue_count", "issues_by_category")}
    analysis = Analysis(
        project_id=project.id,
        kind="data_quality",
        reference_dataset_version_id=ref.id,
        current_dataset_version_id=cur.id,
        config=req,
        summary=summary,
        result=report,
        duration_ms=(time.perf_counter() - start) * 1000,
    )
    db.add(analysis)
    db.flush()
    for i in report["issues"]:
        db.add(
            DataQualityIssueRecord(
                analysis_id=analysis.id,
                check=i["check"],
                category=i["category"],
                severity=i["severity"],
                column=i["column"],
                message=i["message"][:500],
                evidence=i["evidence"],
            )
        )
    severe = [i for i in report["issues"] if i["severity"] in ("high", "critical")]
    if severe:
        raise_incident(
            db,
            project,
            "data_quality_failure",
            "critical" if any(i["severity"] == "critical" for i in severe) else "high",
            f"Data quality failure: {severe[0]['message']}",
            key=f"{ref.id}:{','.join(sorted({i['check'] for i in severe}))}",
            evidence={"issues": severe[:20], "analysis_id": analysis.id},
            analysis_id=analysis.id,
        )
    _store_recommendations(
        db, project, Evidence(quality_issues=report["issues"]), [analysis.id], None
    )
    return analysis


def _eval_cols(dv: DatasetVersion, target: str | None) -> EvalColumns:
    if not target or target not in dv.schema:
        raise ValidationFailed("dataset has no ground-truth target column configured")
    if not dv.prediction_column:
        raise ValidationFailed("dataset has no prediction column configured")
    return EvalColumns(
        target=target,
        prediction=dv.prediction_column,
        probability=dv.probability_column,
        timestamp=dv.timestamp_column,
    )


def run_performance(
    db: Session,
    project: Project,
    model: MLModel,
    mv: ModelVersion,
    cur: DatasetVersion,
    ref: DatasetVersion | None,
    req: dict[str, Any],
) -> Analysis:
    start = time.perf_counter()
    cur_df = ds.load(cur)
    target = cur.target_column or mv.target_column
    cols = _eval_cols(cur, target)
    task = model.task
    current = evaluate_frame(cur_df, task, cols)  # type: ignore[arg-type]
    result: dict[str, Any] = {"task": task, "current": current}
    findings: list[dict[str, Any]] = []
    if ref is not None:
        ref_df = ds.load(ref)
        ref_cols = _eval_cols(ref, ref.target_column or mv.target_column)
        reference = evaluate_frame(ref_df, task, ref_cols)  # type: ignore[arg-type]
        result["reference"] = reference
        tolerance = {
            k: v for k, v in req["degradation_tolerance"].items() if k in current.get("metrics", {})
        }
        findings = compare_to_reference(reference, current, tolerance)
        result["comparison"] = findings
        if task != "regression":
            result["prediction_drift"] = classification_prediction_drift(
                ref_df[ref.prediction_column],
                cur_df[cols.prediction],
                ref_df[ref.probability_column] if ref.probability_column else None,
                cur_df[cols.probability] if cols.probability else None,
            )
        else:
            result["prediction_drift"] = regression_prediction_drift(
                ref_df[ref.prediction_column], cur_df[cols.prediction]
            )
    if req.get("window") and cols.timestamp:
        result["windows"] = windowed_performance(cur_df, task, cols, freq=req["window"])  # type: ignore[arg-type]
    if req.get("subgroup_column"):
        if req["subgroup_column"] not in cur_df.columns:
            raise ValidationFailed("subgroup column not found")
        result["subgroups"] = subgroup_performance(cur_df, task, cols, req["subgroup_column"])  # type: ignore[arg-type]
    result = _jsonable(result)
    degraded = [f for f in findings if f.get("degraded")]
    summary = {
        "labels_available": current.get("available", False),
        "labelled_rows": current.get("labelled_rows"),
        "metrics": {k: v["value"] for k, v in current.get("metrics", {}).items()},
        "degraded_metrics": [f["metric"] for f in degraded],
        "prediction_drift": bool(result.get("prediction_drift", {}).get("drift_detected")),
    }
    analysis = Analysis(
        project_id=project.id,
        kind="performance",
        model_version_id=mv.id,
        reference_dataset_version_id=ref.id if ref else None,
        current_dataset_version_id=cur.id,
        config=_jsonable(req),
        summary=summary,
        result=result,
        duration_ms=(time.perf_counter() - start) * 1000,
    )
    db.add(analysis)
    db.flush()
    for name, m in current.get("metrics", {}).items():
        db.add(
            PerformanceMetricRecord(
                analysis_id=analysis.id,
                model_version_id=mv.id,
                metric=name,
                value=m["value"],
                sample_size=current.get("labelled_rows", 0),
                undefined_reason=m.get("reason"),
            )
        )
    for w in result.get("windows", []):
        for name, m in w.get("metrics", {}).items():
            db.add(
                PerformanceMetricRecord(
                    analysis_id=analysis.id,
                    model_version_id=mv.id,
                    metric=name,
                    value=m["value"],
                    window_start=pd.Timestamp(w["window_start"]).to_pydatetime(),
                    sample_size=w.get("labelled_rows", 0),
                    undefined_reason=m.get("reason"),
                )
            )
    if degraded:
        raise_incident(
            db,
            project,
            "performance_degradation",
            "high",
            f"Performance degraded for {model.name} {mv.version}",
            key=f"{mv.id}:{','.join(sorted(f['metric'] for f in degraded))}",
            evidence={"findings": degraded, "analysis_id": analysis.id},
            model_id=model.id,
            analysis_id=analysis.id,
        )
    if summary["prediction_drift"] and not degraded:
        raise_incident(
            db,
            project,
            "prediction_drift",
            "low",
            f"Prediction drift for {model.name} {mv.version}",
            key=f"{mv.id}",
            evidence={"analysis_id": analysis.id},
            model_id=model.id,
            analysis_id=analysis.id,
        )
    cal = None
    if ref is not None and "calibration_error" in summary["metrics"]:
        ref_cal = result["reference"]["metrics"].get("calibration_error", {}).get("value")
        cur_cal = summary["metrics"]["calibration_error"]
        cal = None if ref_cal is None or cur_cal is None else cur_cal - ref_cal
    _store_recommendations(
        db,
        project,
        Evidence(
            prediction_drift=summary["prediction_drift"],
            labels_available=bool(summary["labels_available"]),
            performance_findings=findings,
            calibration_change=cal,
        ),
        [analysis.id],
        model.id,
    )
    return analysis
