"""ORM entities. Importing this package registers every table on ``Base.metadata``."""

from app.models.dataset import Dataset, DatasetVersion
from app.models.estimation import CalibrationProfile, PerformanceEstimate
from app.models.experiment import Experiment, StressTrialRecord, VulnerabilityFinding
from app.models.incident import (
    AuditEvent,
    Incident,
    IncidentEvent,
    RecommendationRecord,
    ReportRecord,
)
from app.models.monitoring import (
    Analysis,
    DataQualityIssueRecord,
    DriftResultRecord,
    GroundTruthLabel,
    PerformanceMetricRecord,
    PredictionEvent,
)
from app.models.project import Project
from app.models.registry import MLModel, ModelVersion
from app.models.user import ApiKey, User

__all__ = [
    "Analysis",
    "ApiKey",
    "AuditEvent",
    "CalibrationProfile",
    "DataQualityIssueRecord",
    "Dataset",
    "DatasetVersion",
    "DriftResultRecord",
    "Experiment",
    "GroundTruthLabel",
    "Incident",
    "IncidentEvent",
    "MLModel",
    "ModelVersion",
    "PerformanceEstimate",
    "PerformanceMetricRecord",
    "PredictionEvent",
    "Project",
    "RecommendationRecord",
    "ReportRecord",
    "StressTrialRecord",
    "User",
    "VulnerabilityFinding",
]
