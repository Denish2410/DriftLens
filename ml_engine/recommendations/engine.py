"""Deterministic, evidence-based recommendation rules.

Input is an evidence bundle assembled from real monitoring results. Each rule
fires only on concrete evidence and emits a recommendation with its type,
severity, evidence, related metrics, affected features, assumptions, suggested
action, expected benefit and limitations. When evidence is insufficient the
engine recommends investigation rather than inventing certainty, and it never
recommends retraining on prediction drift alone. It never retrains or deploys
anything itself.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}


@dataclass
class Recommendation:
    type: str
    severity: str
    title: str
    evidence: list[str]
    suggested_action: str
    expected_benefit: str
    assumptions: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    related_metrics: dict[str, Any] = field(default_factory=dict)
    affected_features: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Evidence:
    drifted_features: list[str] = field(default_factory=list)
    share_drifted: float = 0.0
    important_features: list[str] = field(default_factory=list)
    prediction_drift: bool = False
    labels_available: bool = True
    performance_findings: list[dict[str, Any]] = field(default_factory=list)
    quality_issues: list[dict[str, Any]] = field(default_factory=list)
    subgroup_degradation: list[dict[str, Any]] = field(default_factory=list)
    calibration_change: float | None = None
    stress_boundaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    previous_version_better: dict[str, Any] | None = None


def recommend(ev: Evidence) -> list[dict[str, Any]]:
    recs: list[Recommendation] = []
    degraded = [f for f in ev.performance_findings if f.get("degraded")]
    pipeline = [i for i in ev.quality_issues if i.get("category") == "pipeline_failure"]
    missing_up = [i for i in ev.quality_issues if i.get("check") == "missing_rate_increase"]
    important_drift = sorted(set(ev.drifted_features) & set(ev.important_features))

    if pipeline:
        recs.append(
            Recommendation(
                "fix_data_pipeline",
                "critical" if any(i["severity"] == "critical" for i in pipeline) else "high",
                "Fix the upstream data pipeline",
                [i["message"] for i in pipeline][:10],
                "Repair the failing pipeline step before interpreting drift or performance.",
                "Removes artefactual drift and restores valid model inputs.",
                ["Issues stem from the ingestion pipeline rather than the real population."],
                ["Downstream drift metrics are unreliable until the pipeline is fixed."],
                affected_features=sorted({i["column"] for i in pipeline if i.get("column")}),
            )
        )

    if missing_up:
        recs.append(
            Recommendation(
                "improve_missing_value_handling",
                "medium",
                "Review missing-value handling",
                [i["message"] for i in missing_up][:10],
                "Find why values go missing; validate the model's imputation for the new rates.",
                "Reduces silent degradation from imputed inputs.",
                ["Imputation strategy was tuned to reference missing rates."],
                [],
                affected_features=[i["column"] for i in missing_up if i.get("column")],
            )
        )

    if degraded and important_drift:
        recs.append(
            Recommendation(
                "retrain_with_representative_data",
                "high",
                "Retrain on recent, representative data",
                [
                    f"{f['metric']} degraded {f['relative_degradation']:.1%} vs reference"
                    for f in degraded
                ]
                + [f"important features drifted: {', '.join(important_drift)}"],
                "Train a candidate on recent labelled data in the Retraining Studio and compare it "
                "with the current version under identical stress tests before promoting it.",
                "Restores performance if the degradation is caused by population change.",
                ["Recent labelled data reflects the current population."],
                ["Retraining cannot fix data pipeline errors; resolve those first."],
                {f["metric"]: f["current"] for f in degraded},
                important_drift,
            )
        )
    elif degraded:
        recs.append(
            Recommendation(
                "investigate_performance",
                "high",
                "Investigate measured performance degradation",
                [f"{f['metric']} degraded {f['relative_degradation']:.1%}" for f in degraded],
                "Inspect subgroups, label quality and recent changes; drift in important "
                "features was not found, so retraining is not yet justified.",
                "Identifies the cause before costly changes.",
                [],
                ["Concept drift without input drift is possible and needs labelled analysis."],
                {f["metric"]: f["current"] for f in degraded},
            )
        )

    if ev.drifted_features and not degraded:
        if not ev.labels_available:
            recs.append(
                Recommendation(
                    "collect_labels",
                    "medium",
                    "Collect ground-truth labels",
                    [
                        f"{len(ev.drifted_features)} features drifted; performance unmeasured"
                    ],
                    "Prioritise labelling recent predictions to measure real performance.",
                    "Turns drift signals into a verified performance assessment.",
                    ["Drift may or may not affect accuracy."],
                    [],
                    affected_features=ev.drifted_features,
                )
            )
        else:
            recs.append(
                Recommendation(
                    "investigate_feature",
                    "medium" if important_drift else "low",
                    "Investigate drifted features",
                    [f"drifted: {', '.join(ev.drifted_features)}"],
                    "Check whether drift reflects a real population change or a data issue; keep "
                    "monitoring performance.",
                    "Early warning before performance degrades.",
                    [],
                    [
                        "Measured performance has not degraded; drift alone does not justify "
                        "retraining."
                    ],
                    affected_features=ev.drifted_features,
                )
            )

    if ev.prediction_drift and not degraded and not ev.drifted_features:
        recs.append(
            Recommendation(
                "continue_monitoring",
                "low",
                "Prediction drift without measured degradation",
                ["model output distribution changed"],
                "Continue monitoring and review the decision threshold if business volumes are "
                "affected.",
                "Avoids unnecessary retraining.",
                [],
                ["Prediction drift alone is not evidence of degraded accuracy."],
            )
        )

    if ev.calibration_change is not None and ev.calibration_change > 0.02:
        recs.append(
            Recommendation(
                "evaluate_calibration",
                "medium",
                "Evaluate probability calibration",
                [f"expected calibration error increased by {ev.calibration_change:.3f}"],
                "Recalibrate (Platt / isotonic) on recent labelled data and review thresholds.",
                "More reliable probability-based decisions.",
                [],
                [],
                {"calibration_error_change": ev.calibration_change},
            )
        )

    for g in ev.subgroup_degradation[:5]:
        recs.append(
            Recommendation(
                "investigate_subgroup",
                "medium",
                f"Investigate subgroup '{g['group']}'",
                [f"{g['metric']} {g['value']:.3f} vs overall {g['overall']:.3f}"],
                "Review data coverage and error patterns for this subgroup.",
                "Reduces uneven model reliability.",
                ["Subgroup sample size is adequate."],
                [],
                {g["metric"]: g["value"]},
            )
        )

    fragile = {
        k: b
        for k, b in ev.stress_boundaries.items()
        if b.get("status") in ("boundary_found", "fails_at_baseline")
    }
    if fragile:
        recs.append(
            Recommendation(
                "review_robustness",
                "medium",
                "Model is fragile under tested stress scenarios",
                [f"{k}: {b['status']} {b.get('boundary_interval')}" for k, b in fragile.items()][
                    :10
                ],
                "Harden preprocessing for the sensitive features or evaluate a more robust model.",
                "Wider margin before the requirement is violated.",
                [],
                ["Boundaries are observed for the tested grid only."],
            )
        )

    if ev.previous_version_better:
        recs.append(
            Recommendation(
                "rollback_model_version",
                "high",
                "Consider rolling back to the previous version",
                [str(ev.previous_version_better)],
                "Compare both versions on the same recent labelled data; roll back via an explicit "
                "promotion if the previous version is confirmed better.",
                "Restores the better measured performance.",
                [],
                ["Requires an explicit, human-approved promotion."],
            )
        )

    if not recs:
        recs.append(
            Recommendation(
                "continue_monitoring",
                "info",
                "No action required",
                ["no drift, degradation or quality issue exceeded configured thresholds"],
                "Continue scheduled monitoring.",
                "Maintains coverage.",
                [],
                ["Absence of alerts depends on configured thresholds and available labels."],
            )
        )
    recs.sort(key=lambda r: ORDER[r.severity], reverse=True)
    return [r.to_dict() for r in recs]
