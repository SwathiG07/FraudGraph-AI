"""Deterministic decision threshold selection using validation data only."""

import numpy as np

from fraudgraph.automl.config import ThresholdConfig
from fraudgraph.automl.errors import AutoMLError
from fraudgraph.automl.evaluation import evaluate_predictions
from fraudgraph.automl.schemas import ThresholdSelection


def select_threshold(
    y_true: object,
    probabilities: object,
    classes: tuple[str, ...],
    positive_label: str,
    config: ThresholdConfig,
    multiclass_predictions: object | None = None,
) -> ThresholdSelection:
    """Select and evaluate a threshold on labels and scores from validation rows."""
    actual = np.asarray([str(value) for value in y_true], dtype=object)
    scores = np.asarray(probabilities, dtype=np.float64)
    if actual.size == 0 or scores.shape != actual.shape:
        raise AutoMLError("Threshold selection requires matching non-empty validation outputs.")
    if positive_label not in classes:
        raise AutoMLError(f"Positive label {positive_label!r} is not a model class.")
    if len(classes) != 2:
        if config.strategy != "default":
            raise AutoMLError("Threshold optimization is available only for binary classification.")
        if multiclass_predictions is None:
            raise AutoMLError("Multiclass threshold reporting requires model class predictions.")
        metrics = evaluate_predictions(
            actual,
            multiclass_predictions,
            scores,
            classes,
            positive_label,
            config.default_threshold,
        )
        return ThresholdSelection(
            threshold=config.default_threshold,
            strategy=config.strategy,
            validation_metrics=metrics,
            objective_value=None,
            note="Multiclass decisions use argmax; the stored threshold is informational only.",
        )

    if config.strategy == "default":
        threshold = config.default_threshold
        objective = None
    else:
        threshold, objective = _choose_binary_threshold(actual, scores, positive_label, config)
    negative_label = next(label for label in classes if label != positive_label)
    predicted = np.where(scores >= threshold, positive_label, negative_label)
    metrics = evaluate_predictions(actual, predicted, scores, classes, positive_label, threshold)
    return ThresholdSelection(
        threshold=threshold,
        strategy=config.strategy,
        validation_metrics=metrics,
        objective_value=objective,
        note=(
            "Thresholds were evaluated on validation probabilities only. "
            "The selected threshold is a business policy choice, not a universal optimum."
        ),
    )


def _choose_binary_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    positive_label: str,
    config: ThresholdConfig,
) -> tuple[float, float]:
    actual_positive = y_true == positive_label
    unique = np.unique(scores)
    if unique.size > 1001:
        candidates = np.unique(
            np.concatenate((np.quantile(unique, np.linspace(0, 1, 201)), [0.0, 0.5, 1.0]))
        )
    else:
        candidates = np.unique(np.concatenate((unique, [0.0, 0.5, 1.0])))

    viable: list[tuple[float, float, float, float]] = []
    for threshold in candidates:
        predicted_positive = scores >= threshold
        tp = int(np.sum(actual_positive & predicted_positive))
        fp = int(np.sum(~actual_positive & predicted_positive))
        fn = int(np.sum(actual_positive & ~predicted_positive))
        tn = int(np.sum(~actual_positive & ~predicted_positive))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        f1 = _f_score(precision, recall, 1.0)
        f2 = _f_score(precision, recall, 2.0)
        if config.strategy == "max_f1":
            viable.append((f1, float(threshold), precision, fpr))
        elif config.strategy == "max_f2":
            viable.append((f2, float(threshold), precision, fpr))
        elif config.strategy == "min_fpr_at_min_recall" and recall >= config.minimum_recall:
            viable.append((-fpr, float(threshold), precision, recall))
        elif config.strategy == "cost_sensitive":
            mean_cost = (fp * config.false_positive_cost + fn * config.false_negative_cost) / len(
                y_true
            )
            viable.append((-mean_cost, float(threshold), precision, fpr))

    if not viable:
        if config.strategy == "min_fpr_at_min_recall":
            raise AutoMLError("No validation threshold satisfies the configured minimum recall.")
        raise AutoMLError("No viable validation threshold could be selected.")
    # Maximize the objective, then prefer higher precision and the higher threshold.
    objective, threshold, _, detail = max(viable, key=lambda row: (row[0], row[2], row[1]))
    if config.strategy == "min_fpr_at_min_recall":
        return threshold, -objective
    if config.strategy == "cost_sensitive":
        return threshold, -objective
    return threshold, objective


def _f_score(precision: float, recall: float, beta: float) -> float:
    denominator = beta**2 * precision + recall
    return (1 + beta**2) * precision * recall / denominator if denominator else 0.0
