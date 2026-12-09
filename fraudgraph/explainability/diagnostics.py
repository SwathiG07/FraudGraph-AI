"""Classification, calibration, and error diagnostics for saved model bundles."""

from typing import Literal

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_curve

from fraudgraph.automl.evaluation import evaluate_predictions
from fraudgraph.automl.model import ModelBundle
from fraudgraph.automl.utils import positive_probabilities, predicted_labels
from fraudgraph.explainability.errors import ExplainabilityError
from fraudgraph.explainability.schemas import CurvePoint, DiagnosticReport, ErrorCase
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.schemas import PreprocessedData

Partition = Literal["training", "validation", "test"]


def diagnose_partition(
    bundle: ModelBundle,
    prepared: PreprocessedData,
    partition: Partition = "test",
    raw_dataset: TabularDataset | None = None,
    calibration_bins: int = 10,
) -> DiagnosticReport:
    """Generate partition-tagged curves, calibration, confusion and error reports."""
    if calibration_bins < 2:
        raise ExplainabilityError("calibration_bins must be at least two")
    if raw_dataset is not None and raw_dataset.row_count != prepared.split.row_count:
        raise ExplainabilityError(
            "raw_dataset must preserve the original row order and row count "
            "used to create the split"
        )
    features, labels, source_indices = _partition_data(prepared, partition)
    probabilities, classes = positive_probabilities(
        bundle.estimator, features, bundle.positive_label
    )
    predictions = predicted_labels(
        bundle.estimator, features, bundle.positive_label, bundle.threshold
    )
    return _build_report(
        bundle,
        labels,
        probabilities,
        predictions,
        classes,
        source_indices,
        partition,
        raw_dataset,
        calibration_bins,
        prepared.manifest.metadata.target_column,
    )


def diagnose_raw_dataset(
    bundle: ModelBundle,
    dataset: TabularDataset,
    target_column: str,
    partition: str,
    calibration_bins: int = 10,
) -> DiagnosticReport:
    """Diagnose a labeled raw dataset with the saved transform; this does not refit it."""
    if target_column not in dataset.columns:
        raise ExplainabilityError(f"Target column {target_column!r} is absent from diagnostic data")
    target_index = dataset.columns.index(target_column)
    labels = tuple(row[target_index] for row in dataset.rows)
    if any(value is None for value in labels):
        raise ExplainabilityError("Diagnostic labels must be present for every row")
    predictions = bundle.predict(dataset)
    probabilities = np.asarray(
        [item.positive_probability for item in predictions.predictions], dtype=np.float64
    )
    predicted = np.asarray([item.predicted_label for item in predictions.predictions], dtype=object)
    classes = tuple(bundle.classes)
    return _build_report(
        bundle,
        np.asarray(labels, dtype=object),
        probabilities,
        predicted,
        classes,
        tuple(range(dataset.row_count)),
        partition,
        dataset,
        calibration_bins,
        target_column,
    )


def _build_report(
    bundle,
    labels,
    probabilities,
    predictions,
    classes,
    source_indices,
    partition,
    raw_dataset,
    calibration_bins,
    target_column,
):
    if calibration_bins < 2:
        raise ExplainabilityError("calibration_bins must be at least two")
    metrics = evaluate_predictions(
        labels, predictions, probabilities, classes, bundle.positive_label, bundle.threshold
    )
    y_binary = np.asarray([str(value) == bundle.positive_label for value in labels], dtype=np.int8)
    notes: list[str] = []
    if np.unique(y_binary).size < 2:
        pr_points: tuple[CurvePoint, ...] = ()
        roc_points: tuple[CurvePoint, ...] = ()
        notes.append(
            "ROC and precision-recall curves are omitted because this partition contains one class."
        )
    else:
        precision, recall, pr_thresholds = precision_recall_curve(y_binary, probabilities)
        pr_points = tuple(
            CurvePoint(
                float(recall[i]),
                float(precision[i]),
                float(pr_thresholds[i]) if i < len(pr_thresholds) else None,
            )
            for i in range(len(precision))
        )
        fpr, tpr, roc_thresholds = roc_curve(y_binary, probabilities)
        roc_points = tuple(
            CurvePoint(
                float(fpr[i]),
                float(tpr[i]),
                float(roc_thresholds[i]) if np.isfinite(roc_thresholds[i]) else None,
            )
            for i in range(len(fpr))
        )

    fractions, mean_predictions = calibration_curve(
        y_binary,
        probabilities,
        n_bins=min(calibration_bins, len(labels)),
        strategy="uniform",
    )
    calibration = tuple(
        CurvePoint(float(mean_predictions[i]), float(fractions[i])) for i in range(len(fractions))
    )
    brier = (
        float(brier_score_loss(y_binary, probabilities)) if len(np.unique(y_binary)) > 0 else None
    )
    fp_cases, fn_cases = _error_cases(
        labels, predictions, probabilities, source_indices, raw_dataset, bundle.positive_label
    )
    probability_summary = {
        "minimum": float(np.min(probabilities)),
        "p25": float(np.quantile(probabilities, 0.25)),
        "median": float(np.median(probabilities)),
        "mean": float(np.mean(probabilities)),
        "p75": float(np.quantile(probabilities, 0.75)),
        "maximum": float(np.max(probabilities)),
    }
    error_confidence = [case.confidence for case in (*fp_cases, *fn_cases)]
    error_summary = {
        "false_positive_count": len(fp_cases),
        "false_negative_count": len(fn_cases),
        "mean_error_confidence": float(np.mean(error_confidence)) if error_confidence else None,
        "grouped_feature_summary_available": raw_dataset is not None,
    }
    if raw_dataset is not None:
        error_summary["feature_groups"] = _error_groups(
            fp_cases, fn_cases, raw_dataset, target_column
        )
    return DiagnosticReport(
        model_name=bundle.model_name,
        dataset_partition=partition,
        sample_count=len(labels),
        metrics=metrics.to_dict(),
        precision_recall_curve=pr_points,
        roc_curve=roc_points,
        calibration_curve=calibration,
        brier_score=brier,
        probability_summary=probability_summary,
        confusion_matrix=metrics.confusion_matrix,
        false_positives=fp_cases,
        false_negatives=fn_cases,
        error_summary=error_summary,
        notes=tuple(notes),
    )


def _partition_data(prepared, partition: Partition):
    if partition == "training":
        return prepared.X_train, prepared.y_train, prepared.split.train_indices
    if partition == "validation":
        return prepared.X_validation, prepared.y_validation, prepared.split.validation_indices
    if partition == "test":
        return prepared.X_test, prepared.y_test, prepared.split.test_indices
    raise ExplainabilityError(f"Unsupported diagnostics partition: {partition!r}")


def _error_cases(labels, predictions, probabilities, indices, raw_dataset, positive_label):
    cases = {"false_positive": [], "false_negative": []}
    for local, (actual, predicted, probability, source_index) in enumerate(
        zip(labels, predictions, probabilities, indices, strict=True)
    ):
        actual = str(actual)
        predicted = str(predicted)
        kind = None
        if predicted == positive_label and actual != positive_label:
            kind = "false_positive"
        elif predicted != positive_label and actual == positive_label:
            kind = "false_negative"
        if kind is None:
            continue
        values = {}
        if raw_dataset is not None:
            if source_index >= raw_dataset.row_count:
                raise ExplainabilityError(
                    "raw_dataset rows do not align with the Phase 2 split indices"
                )
            values = dict(zip(raw_dataset.columns, raw_dataset.rows[source_index], strict=True))
        cases[kind].append(
            ErrorCase(
                row_index=int(source_index),
                actual_label=actual,
                predicted_label=predicted,
                positive_probability=float(probability),
                confidence=float(max(probability, 1 - probability)),
                error_type=kind,
                feature_values=values,
            )
        )
    return tuple(cases["false_positive"]), tuple(cases["false_negative"])


def _error_groups(fp_cases, fn_cases, raw_dataset, target_column):
    result = {}
    target_features = tuple(column for column in raw_dataset.columns if column != target_column)[
        :10
    ]
    for feature in target_features:
        result[feature] = {}
        for label, cases in (("false_positive", fp_cases), ("false_negative", fn_cases)):
            counts = {}
            for case in cases:
                value = case.feature_values.get(feature)
                key = "<missing>" if value is None else str(value)
                counts[key] = counts.get(key, 0) + 1
            result[feature][label] = counts
    return result
