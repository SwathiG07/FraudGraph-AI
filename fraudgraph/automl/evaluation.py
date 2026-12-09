"""Safe deterministic fraud-focused classification metrics."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    matthews_corrcoef,
    roc_auc_score,
)

from fraudgraph.automl.errors import AutoMLError
from fraudgraph.automl.schemas import EvaluationMetrics


def evaluate_predictions(
    y_true: Any,
    y_predicted: Any,
    positive_probabilities: Any,
    classes: tuple[str, ...],
    positive_label: str,
    threshold: float,
) -> EvaluationMetrics:
    """Evaluate positive-class performance and full-class reporting safely."""
    actual = np.asarray([str(value) for value in y_true], dtype=object)
    predicted = np.asarray([str(value) for value in y_predicted], dtype=object)
    probabilities = np.asarray(positive_probabilities, dtype=np.float64)
    if actual.size == 0:
        raise AutoMLError("Evaluation requires at least one labeled row.")
    if predicted.shape != actual.shape or probabilities.shape != actual.shape:
        raise AutoMLError("Labels and probability outputs must have matching row counts.")
    if positive_label not in classes:
        raise AutoMLError(f"Positive label {positive_label!r} is not a model class.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise AutoMLError("Model probabilities must be finite values between zero and one.")

    actual_positive = actual == positive_label
    predicted_positive = predicted == positive_label
    tp = int(np.sum(actual_positive & predicted_positive))
    fp = int(np.sum(~actual_positive & predicted_positive))
    fn = int(np.sum(actual_positive & ~predicted_positive))
    tn = int(np.sum(~actual_positive & ~predicted_positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = _f_score(precision, recall, beta=1.0)
    f2 = _f_score(precision, recall, beta=2.0)
    fpr = fp / (fp + tn) if fp + tn else None
    fnr = fn / (fn + tp) if fn + tp else None
    specificity = tn / (tn + fp) if tn + fp else None
    balanced = (recall + specificity) / 2 if specificity is not None and fnr is not None else None
    binary_labels = actual_positive.astype(np.int8)
    if np.unique(binary_labels).size == 2:
        average_precision = float(average_precision_score(binary_labels, probabilities))
        try:
            roc_auc = float(roc_auc_score(binary_labels, probabilities))
        except ValueError:
            roc_auc = None
    else:
        average_precision = None
        roc_auc = None

    try:
        mcc = float(matthews_corrcoef(actual, predicted))
    except ValueError:
        mcc = 0.0
    try:
        report = classification_report(
            actual,
            predicted,
            labels=list(classes),
            output_dict=True,
            zero_division=0,
        )
    except ValueError:
        report = {}
    return EvaluationMetrics(
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        f2=f2,
        roc_auc=roc_auc,
        average_precision=average_precision,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        specificity=specificity,
        balanced_accuracy=balanced,
        matthews_correlation=mcc,
        fraud_prevalence=float(np.mean(actual_positive)),
        confusion_matrix=((tn, fp), (fn, tp)),
        classification_report=report,
        positive_label=positive_label,
    )


def _f_score(precision: float, recall: float, beta: float) -> float:
    denominator = beta**2 * precision + recall
    if denominator == 0:
        return 0.0
    return (1 + beta**2) * precision * recall / denominator
