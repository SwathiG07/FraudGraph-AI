"""Shared model-label and probability helpers."""

from typing import Any

import numpy as np

from fraudgraph.automl.config import AutoMLConfig
from fraudgraph.automl.errors import AutoMLError


def string_classes(values: Any) -> tuple[str, ...]:
    return tuple(sorted({str(value) for value in values}))


def choose_positive_label(classes: tuple[str, ...], config: AutoMLConfig) -> str:
    if config.positive_label is not None:
        if config.positive_label not in classes:
            raise AutoMLError(
                f"Configured positive label {config.positive_label!r} is not among training "
                f"classes {classes}."
            )
        return config.positive_label
    preferred = ("fraud", "positive", "yes", "true", "1")
    lowered = {label.casefold(): label for label in classes}
    for label in preferred:
        if label in lowered:
            return lowered[label]
    return classes[-1]


def positive_probabilities(
    estimator: Any, features: Any, positive_label: str
) -> tuple[np.ndarray, tuple[str, ...]]:
    class_labels = tuple(str(value) for value in estimator.classes_)
    if positive_label not in class_labels:
        raise AutoMLError(
            f"Positive class {positive_label!r} is absent from fitted estimator classes "
            f"{class_labels}."
        )
    probabilities = np.asarray(estimator.predict_proba(features), dtype=np.float64)
    positive_index = class_labels.index(positive_label)
    return probabilities[:, positive_index], class_labels


def predicted_labels(
    estimator: Any, features: Any, positive_label: str, threshold: float
) -> np.ndarray:
    class_labels = tuple(str(value) for value in estimator.classes_)
    if len(class_labels) == 2:
        positive, _ = positive_probabilities(estimator, features, positive_label)
        negative_label = next(label for label in class_labels if label != positive_label)
        return np.where(positive >= threshold, positive_label, negative_label)
    indices = np.argmax(estimator.predict_proba(features), axis=1)
    return np.asarray([class_labels[index] for index in indices], dtype=object)


def training_sample_weights(
    y_train: Any, class_weights: tuple[tuple[str, float], ...]
) -> np.ndarray | None:
    if not class_weights:
        return None
    weights = dict(class_weights)
    return np.asarray([weights.get(str(label), 1.0) for label in y_train], dtype=np.float64)


def metric_value(metrics: Any, name: str) -> float | None:
    return getattr(metrics, name, None)
