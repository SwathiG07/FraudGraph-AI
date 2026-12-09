"""Typed results for evaluation, tuning, comparison, and inference."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EvaluationMetrics:
    threshold: float
    precision: float
    recall: float
    f1: float
    f2: float
    roc_auc: float | None
    average_precision: float | None
    false_positive_rate: float | None
    false_negative_rate: float | None
    specificity: float | None
    balanced_accuracy: float | None
    matthews_correlation: float
    fraud_prevalence: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    classification_report: dict[str, Any]
    positive_label: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    strategy: str
    validation_metrics: EvaluationMetrics
    objective_value: float | None
    note: str


@dataclass(frozen=True)
class TuningTrial:
    number: int
    state: str
    value: float | None
    parameters: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class TuningResult:
    model_name: str
    metric: str
    best_parameters: dict[str, Any]
    best_value: float
    trials: tuple[TuningTrial, ...]
    sampler_seed: int


@dataclass(frozen=True)
class ModelRun:
    model_name: str
    parameters: dict[str, Any]
    random_state: int
    training_seconds: float
    threshold: float
    validation_metrics: EvaluationMetrics
    tuning: TuningResult | None = None


@dataclass(frozen=True)
class SkippedModel:
    model_name: str
    reason: str


@dataclass(frozen=True)
class PredictionRecord:
    row_index: int
    positive_probability: float
    predicted_label: str
    class_probabilities: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class PredictionResult:
    model_name: str
    positive_label: str
    threshold: float
    predictions: tuple[PredictionRecord, ...]


@dataclass(frozen=True)
class AutoMLResult:
    model_bundle: Any
    candidate_runs: tuple[ModelRun, ...]
    skipped_models: tuple[SkippedModel, ...]
    selected_model: str
    selection_metric: str
    selection_value: float
    test_metrics: EvaluationMetrics

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_runs": [asdict(run) for run in self.candidate_runs],
            "skipped_models": [asdict(model) for model in self.skipped_models],
            "selected_model": self.selected_model,
            "selection_metric": self.selection_metric,
            "selection_value": self.selection_value,
            "test_metrics": asdict(self.test_metrics),
            "feature_metadata": asdict(self.model_bundle.preprocessor.manifest.metadata),
            "model_configuration": {
                "automl": asdict(self.model_bundle.automl_config),
                "threshold": asdict(self.model_bundle.threshold_config),
                "model_parameters": self.model_bundle.model_parameters,
                "positive_label": self.model_bundle.positive_label,
                "package_versions": self.model_bundle.package_versions,
            },
        }
