"""Inference-ready fitted model and preprocessing bundle."""

import math
from dataclasses import dataclass
from typing import Any

from fraudgraph.automl.config import AutoMLConfig, ThresholdConfig
from fraudgraph.automl.errors import AutoMLError
from fraudgraph.automl.schemas import EvaluationMetrics, PredictionRecord, PredictionResult
from fraudgraph.automl.utils import positive_probabilities, predicted_labels
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.pipeline import FittedPreprocessor


@dataclass(frozen=True)
class ModelBundle:
    model_name: str
    estimator: Any
    preprocessor: FittedPreprocessor
    classes: tuple[str, ...]
    positive_label: str
    threshold: float
    model_parameters: dict[str, Any]
    automl_config: AutoMLConfig
    threshold_config: ThresholdConfig
    random_state: int
    selection_metric: str
    validation_metrics: EvaluationMetrics
    test_metrics: EvaluationMetrics
    package_versions: dict[str, str]

    def __post_init__(self) -> None:
        if not self.model_name or not self.preprocessor.is_fitted:
            raise ValueError("model bundle requires a named estimator and fitted preprocessor")
        if self.positive_label not in self.classes:
            raise ValueError("positive label must be one of the model classes")
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("model decision threshold must be in [0, 1]")

    def predict(self, dataset: TabularDataset) -> PredictionResult:
        """Predict using the saved transform; this method never fits preprocessing."""
        try:
            features = self.preprocessor.transform(dataset)
            positive, classes = positive_probabilities(
                self.estimator, features, self.positive_label
            )
            labels = predicted_labels(self.estimator, features, self.positive_label, self.threshold)
            probability_matrix = self.estimator.predict_proba(features)
        except (ValueError, TypeError) as exc:
            if isinstance(exc, AutoMLError):
                raise
            raise AutoMLError(
                "Raw inputs could not be transformed and scored by the saved model."
            ) from exc

        predictions = tuple(
            PredictionRecord(
                row_index=index,
                positive_probability=float(positive[index]),
                predicted_label=str(labels[index]),
                class_probabilities=tuple(
                    (classes[column], float(probability_matrix[index, column]))
                    for column in range(len(classes))
                ),
            )
            for index in range(len(positive))
        )
        return PredictionResult(
            model_name=self.model_name,
            positive_label=self.positive_label,
            threshold=self.threshold,
            predictions=predictions,
        )
