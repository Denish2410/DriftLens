"""Root-cause investigation: rank features for investigation, with evidence.

Signals per feature (each normalised to [0, 1]):
* drift      - share of detectors flagging the feature, scaled by effect size;
* importance - permutation or SHAP importance relative to the top feature;
* quality    - severity of data-quality issues on the feature;
* stress     - stress-test loss AUC relative to the most sensitive scenario.

The weighted sum is an *investigation priority*. A high score means a feature
is a potential contributor worth examining; it is an association, not proof
that the feature caused any degradation.
"""

from __future__ import annotations

from typing import Any

DEFAULT_WEIGHTS = {"drift": 0.35, "importance": 0.3, "quality": 0.2, "stress": 0.15}
SEVERITY_SCORE = {"critical": 1.0, "high": 0.8, "medium": 0.5, "low": 0.2, "info": 0.0}
DISCLAIMER = (
    "Priorities reflect association between signals, not causation. Treat ranked "
    "features as potential contributors to investigate."
)


def rank_features(
    drift_report: dict[str, Any] | None = None,
    importance: list[dict[str, Any]] | None = None,
    quality_report: dict[str, Any] | None = None,
    feature_ranking: list[dict[str, Any]] | None = None,
    performance_degraded: bool | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    signals: dict[str, dict[str, float]] = {}
    evidence: dict[str, list[str]] = {}

    def add(feature: str, key: str, value: float, note: str) -> None:
        signals.setdefault(feature, {})[key] = max(signals.get(feature, {}).get(key, 0.0), value)
        evidence.setdefault(feature, []).append(note)

    for f in (drift_report or {}).get("features", []):
        ok = [r for r in f["results"] if r["status"] == "ok"]
        if not ok:
            continue
        votes = sum(r["drift_detected"] for r in ok) / len(ok)
        effects = [min(1.0, abs(r["effect_size"])) for r in ok if r.get("effect_size") is not None]
        strength = votes * (0.5 + 0.5 * (max(effects) if effects else 0.0))
        if votes > 0:
            add(
                f["feature"],
                "drift",
                strength,
                f"{sum(r['drift_detected'] for r in ok)}/{len(ok)} drift detectors flagged it",
            )

    if importance:
        top = max(
            (abs(r.get("importance_mean", r.get("mean_abs_shap", 0.0))) for r in importance),
            default=0.0,
        )
        for r in importance:
            val = abs(r.get("importance_mean", r.get("mean_abs_shap", 0.0)))
            if top > 0 and val > 0:
                add(r["feature"], "importance", val / top, f"model importance {val:.4g}")

    for issue in (quality_report or {}).get("issues", []):
        if issue.get("column"):
            add(
                issue["column"],
                "quality",
                SEVERITY_SCORE[issue["severity"]],
                f"quality: {issue['check']} ({issue['severity']})",
            )

    if feature_ranking:
        top = max((r["max_loss_auc"] for r in feature_ranking), default=0.0)
        for r in feature_ranking:
            if top > 0 and r["max_loss_auc"] > 0:
                add(
                    r["feature"],
                    "stress",
                    r["max_loss_auc"] / top,
                    f"stress-test loss AUC {r['max_loss_auc']:.4g}",
                )

    ranked = []
    for feature, sig in signals.items():
        score = sum(w[k] * sig.get(k, 0.0) for k in w)
        if performance_degraded and sig.get("drift", 0) > 0 and sig.get("importance", 0) > 0.3:
            evidence[feature].append("drifted, important and measured performance degraded")
        ranked.append(
            {
                "feature": feature,
                "priority": round(float(score), 4),
                "signals": {k: round(sig.get(k, 0.0), 4) for k in w},
                "evidence": evidence[feature],
                "label": "potential contributor",
            }
        )
    ranked.sort(key=lambda r: r["priority"], reverse=True)
    return {
        "features": ranked,
        "weights": w,
        "performance_degraded": performance_degraded,
        "disclaimer": DISCLAIMER,
    }
