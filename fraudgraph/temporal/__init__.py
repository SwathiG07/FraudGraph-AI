"""Temporal behavioral features and unsupervised anomaly detection."""

from fraudgraph.temporal.anomaly import (
    FittedAnomalyDetector,
    fit_anomaly_detector,
    score_anomaly_detector,
)
from fraudgraph.temporal.config import AnomalyConfig, TemporalFeatureConfig
from fraudgraph.temporal.errors import AnomalyError, TemporalError
from fraudgraph.temporal.features import engineer_temporal_features
from fraudgraph.temporal.integration import append_temporal_features
from fraudgraph.temporal.schemas import (
    AnomalyRecord,
    AnomalyReport,
    TemporalFeatureMetadata,
    TemporalFeatureRecord,
    TemporalFeatureResult,
)

__all__ = [
    "AnomalyConfig",
    "AnomalyError",
    "AnomalyRecord",
    "AnomalyReport",
    "FittedAnomalyDetector",
    "TemporalError",
    "TemporalFeatureConfig",
    "TemporalFeatureMetadata",
    "TemporalFeatureRecord",
    "TemporalFeatureResult",
    "append_temporal_features",
    "engineer_temporal_features",
    "fit_anomaly_detector",
    "score_anomaly_detector",
]
