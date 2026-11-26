"""Report assembly and export (JSON, formula-safe CSV, printable HTML).

Every report records the model version, dataset versions, experiment/analysis
identifiers, timestamp, methods, thresholds, sample sizes, actual results,
recommendations and limitations, all copied from stored results.
"""

from __future__ import annotations

import csv
import html
import io
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailed
from app.models import Analysis, Experiment, Incident, IncidentEvent, Project, RecommendationRecord
from app.repositories.scoped import get_experiment, get_model, get_scoped
from app.workers.runner import load_artifact
from ml_engine.reporting.csv_safety import sanitize_row

ANALYSIS_REPORTS = {"drift": "drift", "performance": "performance", "data_quality": "data_quality"}
EXPERIMENT_REPORTS = {
    "stress_test": "stress_test",
    "vulnerability": "stress_test",
    "benchmark": "benchmark",
    "retraining": "training",
}
LIMITATIONS = {
    "drift": [
        "Statistical significance is not business importance.",
        "Distance metrics have no p-values; thresholds are configurable heuristics.",
    ],
    "performance": ["Rows without ground truth are excluded; delayed labels can change results."],
    "data_quality": ["Checks compare against the reference schema and may miss semantic errors."],
    "stress_test": ["Results hold for the tested scenarios, severities and dataset only."],
    "vulnerability": ["Missing cells were not measured and are not estimated."],
    "benchmark": ["Rankings are specific to the synthetic scenarios and seeds used."],
    "retraining": ["Candidates are never promoted automatically."],
    "incident_history": ["Covers incidents recorded by DriftLens only."],
    "model_health": [
        "Summarises the latest stored analyses; stale analyses may not reflect current behaviour."
    ],
}


def _recs(db: Session, project_id: int, analysis_id: int | None) -> list[dict[str, Any]]:
    rows = db.scalars(
        select(RecommendationRecord)
        .where(RecommendationRecord.project_id == project_id)
        .order_by(RecommendationRecord.id.desc())
        .limit(50)
    )
    return [
        r.payload
        for r in rows
        if analysis_id is None or analysis_id in (r.source_analysis_ids or [])
    ][:10]


def build_report(db: Session, project: Project, req: dict[str, Any]) -> dict[str, Any]:
    rtype = req["report_type"]
    base: dict[str, Any] = {
        "report_type": rtype,
        "project": project.name,
        "generated_at": datetime.now(UTC).isoformat(),
        "limitations": LIMITATIONS[rtype],
    }
    if rtype in ANALYSIS_REPORTS:
        if not req.get("analysis_id"):
            raise ValidationFailed("analysis_id is required for this report type")
        a = get_scoped(db, Analysis, req["analysis_id"], project.id, "Analysis")
        if a.kind != ANALYSIS_REPORTS[rtype]:
            raise ValidationFailed(f"analysis {a.id} is a {a.kind} analysis")
        return {
            **base,
            "analysis_id": a.id,
            "model_version_id": a.model_version_id,
            "reference_dataset_version_id": a.reference_dataset_version_id,
            "current_dataset_version_id": a.current_dataset_version_id,
            "methods_and_thresholds": a.config,
            "summary": a.summary,
            "results": a.result,
            "recommendations": _recs(db, project.id, a.id),
        }
    if rtype in EXPERIMENT_REPORTS:
        if not req.get("experiment_id"):
            raise ValidationFailed("experiment_id is required for this report type")
        e = get_experiment(db, req["experiment_id"], project.id)
        if e.type != EXPERIMENT_REPORTS[rtype]:
            raise ValidationFailed(f"experiment {e.id} is a {e.type} experiment")
        if e.status != "completed":
            raise ValidationFailed("only completed experiments can be reported")
        artifact = load_artifact(e) or {}
        body = artifact.get("vulnerability_map") if rtype == "vulnerability" else artifact
        return {
            **base,
            "experiment_id": e.id,
            "model_version_id": e.model_version_id,
            "dataset_version_id": e.dataset_version_id,
            "seed": e.seed,
            "methods_and_thresholds": e.config,
            "summary": e.summary,
            "results": body,
            "environment": e.environment,
            "recommendations": _recs(db, project.id, None),
        }
    if rtype == "incident_history":
        incidents = list(
            db.scalars(
                select(Incident)
                .where(Incident.project_id == project.id)
                .order_by(Incident.id.desc())
                .limit(500)
            )
        )
        events = {
            i.id: [
                {
                    "type": ev.event_type,
                    "from": ev.from_status,
                    "to": ev.to_status,
                    "note": ev.note,
                    "at": ev.created_at.isoformat(),
                }
                for ev in db.scalars(select(IncidentEvent).where(IncidentEvent.incident_id == i.id))
            ]
            for i in incidents
        }
        return {
            **base,
            "results": [
                {
                    "id": i.id,
                    "type": i.type,
                    "severity": i.severity,
                    "status": i.status,
                    "title": i.title,
                    "occurrences": i.occurrences,
                    "first_seen": i.first_seen_at.isoformat(),
                    "events": events[i.id],
                }
                for i in incidents
            ],
        }
    # model_health
    if not req.get("model_id"):
        raise ValidationFailed("model_id is required for a model health report")
    m = get_model(db, req["model_id"], project.id)
    latest = {}
    for kind in ("drift", "performance", "data_quality"):
        a = db.scalar(
            select(Analysis)
            .where(Analysis.project_id == project.id, Analysis.kind == kind)
            .order_by(Analysis.id.desc())
        )
        latest[kind] = (
            None
            if a is None
            else {"analysis_id": a.id, "summary": a.summary, "created_at": a.created_at.isoformat()}
        )
    stress = db.scalar(
        select(Experiment)
        .where(
            Experiment.project_id == project.id,
            Experiment.type == "stress_test",
            Experiment.status == "completed",
        )
        .order_by(Experiment.id.desc())
    )
    open_inc = db.scalars(
        select(Incident).where(
            Incident.project_id == project.id,
            Incident.model_id == m.id,
            Incident.status != "resolved",
        )
    )
    return {
        **base,
        "model": {
            "id": m.id,
            "name": m.name,
            "task": m.task,
            "active_version_id": m.active_version_id,
        },
        "results": {
            "latest_analyses": latest,
            "latest_stress_test": None
            if stress is None
            else {"experiment_id": stress.id, "summary": stress.summary},
            "open_incidents": [
                {"id": i.id, "severity": i.severity, "title": i.title} for i in open_inc
            ],
        },
        "recommendations": _recs(db, project.id, None),
    }


def _flatten(prefix: str, obj: Any, rows: list[list[Any]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, rows)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:2000]):
            _flatten(f"{prefix}[{i}]", v, rows)
    else:
        rows.append([prefix, obj])


SENSITIVE_KEYS = {"features", "rows"}


def to_csv(content: dict[str, Any]) -> str:
    rows: list[list[Any]] = []
    _flatten("", {k: v for k, v in content.items() if k not in SENSITIVE_KEYS}, rows)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["field", "value"])
    for r in rows:
        w.writerow(sanitize_row(r))
    return buf.getvalue()


def to_html(title: str, content: dict[str, Any]) -> str:
    def render(obj: Any, depth: int = 0) -> str:
        if isinstance(obj, dict):
            items = "".join(
                f"<tr><th>{html.escape(str(k))}</th><td>{render(v, depth + 1)}</td></tr>"
                for k, v in obj.items()
            )
            return f"<table>{items}</table>"
        if isinstance(obj, list):
            if depth > 4 or len(obj) > 200:
                return f"<pre>{html.escape(json.dumps(obj[:200], default=str)[:5000])}</pre>"
            return "<ol>" + "".join(f"<li>{render(v, depth + 1)}</li>" for v in obj) + "</ol>"
        return html.escape("" if obj is None else str(obj))

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>body{{font-family:system-ui,sans-serif;"
        "margin:2rem;color:#111}table{border-collapse:collapse;margin:.25rem 0}"
        "th,td{border:1px solid #ccc;padding:.25rem .5rem;text-align:left;vertical-align:top;"
        "font-size:.85rem}th{background:#f4f4f5}@media print{body{margin:0}}</style></head>"
        f"<body><h1>{html.escape(title)}</h1>{render(content)}</body></html>"
    )
