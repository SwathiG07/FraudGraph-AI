"""Resource-conscious automated classification and fraud evaluation."""

from fraudgraph.automl.artifacts import load_model_bundle
from fraudgraph.automl.config import AutoMLConfig, OptunaConfig, ThresholdConfig
from fraudgraph.automl.errors import AutoMLError, OptionalDependencyError
from fraudgraph.automl.model import ModelBundle
from fraudgraph.automl.schemas import AutoMLResult, EvaluationMetrics
from fraudgraph.automl.trainer import train_and_compare
from fraudgraph.automl.tuning import tune_model

__all__ = [
    "AutoMLError",
    "AutoMLConfig",
    "AutoMLResult",
    "EvaluationMetrics",
    "ModelBundle",
    "OptunaConfig",
    "OptionalDependencyError",
    "ThresholdConfig",
    "load_model_bundle",
    "train_and_compare",
    "tune_model",
]
