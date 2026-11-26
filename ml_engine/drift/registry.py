"""Catalogue of available two-sample detectors and their defaults per data kind."""

from __future__ import annotations

from typing import Any

from ml_engine.drift.base import BaseDetector, DataKind, DetectorInfo
from ml_engine.drift.category_frequency import UnseenCategoryDetector
from ml_engine.drift.chi_square import ChiSquareDetector
from ml_engine.drift.hellinger import HellingerDetector
from ml_engine.drift.jensen_shannon import CategoricalJensenShannonDetector, JensenShannonDetector
from ml_engine.drift.ks_test import KSDetector
from ml_engine.drift.multivariate import (
    ClassifierTwoSampleDetector,
    MMDDetector,
    PCAReconstructionDetector,
)
from ml_engine.drift.psi import PSIDetector
from ml_engine.drift.total_variation import TotalVariationDetector
from ml_engine.drift.wasserstein import WassersteinDetector

DETECTORS: dict[str, type[BaseDetector]] = {
    cls.info.name: cls
    for cls in (
        KSDetector,
        PSIDetector,
        WassersteinDetector,
        JensenShannonDetector,
        HellingerDetector,
        ChiSquareDetector,
        CategoricalJensenShannonDetector,
        TotalVariationDetector,
        UnseenCategoryDetector,
        PCAReconstructionDetector,
        MMDDetector,
        ClassifierTwoSampleDetector,
    )
}

DEFAULT_NUMERICAL = ("ks_test", "psi", "wasserstein")
DEFAULT_CATEGORICAL = ("chi_square", "total_variation", "unseen_categories")
DEFAULT_MULTIVARIATE = ("pca_reconstruction",)


def get_detector(name: str, **params: Any) -> BaseDetector:
    try:
        cls = DETECTORS[name]
    except KeyError as exc:
        raise KeyError(f"unknown detector {name!r}; available: {sorted(DETECTORS)}") from exc
    return cls(**params)


def detectors_for(kind: DataKind) -> list[DetectorInfo]:
    return [cls.info for cls in DETECTORS.values() if cls.info.data_kind == kind]


def describe_all() -> list[dict[str, Any]]:
    return [
        {
            "name": c.info.name,
            "version": c.info.version,
            "data_kind": str(c.info.data_kind),
            "decision_basis": str(c.info.decision_basis),
            "default_threshold": c.info.default_threshold,
            "min_samples": c.info.min_samples,
            "description": c.info.description,
            "input_requirements": c.info.input_requirements,
        }
        for c in DETECTORS.values()
    ]
