"""Validation-driven model comparison with a single final test evaluation."""

from time import perf_counter
from typing import Any

import numpy as np
import sklearn

from fraudgraph.automl.config import AutoMLConfig, OptunaConfig, ThresholdConfig
from fraudgraph.automl.errors import AutoMLError
from fraudgraph.automl.evaluation import evaluate_predictions
from fraudgraph.automl.model import ModelBundle
from fraudgraph.automl.registry import build_estimator, default_parameters
from fraudgraph.automl.schemas import AutoMLResult, ModelRun, SkippedModel
from fraudgraph.automl.thresholds import select_threshold
from fraudgraph.automl.tuning import tune_model
from fraudgraph.automl.utils import (
    choose_positive_label,
    metric_value,
    positive_probabilities,
    predicted_labels,
    training_sample_weights,
)
from fraudgraph.preprocessing.schemas import PreprocessedData


def train_and_compare(
    prepared: PreprocessedData,
    config: AutoMLConfig | None = None,
    threshold_config: ThresholdConfig | None = None,
    optuna_config: OptunaConfig | None = None,
) -> AutoMLResult:
    """Fit candidates on train, choose using validation, and evaluate winner on test once."""
    settings = config or AutoMLConfig()
    threshold_settings = threshold_config or ThresholdConfig()
    if prepared.split.target_task != "classification":
        raise AutoMLError("Automated model comparison currently requires a classification target.")
    train_classes = tuple(sorted({str(value) for value in prepared.y_train}))
    if len(train_classes) < 2:
        raise AutoMLError("Training partition must contain at least two target classes.")
    positive_label = choose_positive_label(train_classes, settings)
    validation_classes = {str(value) for value in prepared.y_validation}
    unknown_validation_classes = validation_classes - set(train_classes)
    if unknown_validation_classes:
        raise AutoMLError(
            "Validation labels contain classes absent from training: "
            f"{sorted(unknown_validation_classes)}."
        )
    weights = (
        training_sample_weights(prepared.y_train, prepared.class_weights)
        if settings.use_preprocessing_class_weights
        else None
    )

    runs: list[ModelRun] = []
    skipped: list[SkippedModel] = []
    estimators: dict[str, Any] = {}
    for name in settings.candidate_models:
        if name == "hist_gradient_boosting" and (
            _is_sparse(prepared.X_train) or _is_sparse(prepared.X_validation)
        ):
            skipped.append(
                SkippedModel(name, "HistGradientBoosting requires dense features; input is sparse.")
            )
            continue
        tuning = None
        parameters = default_parameters(name, settings)
        if optuna_config is not None:
            tuning = tune_model(prepared, name, settings, optuna_config, positive_label)
            parameters.update(tuning.best_parameters)
        estimator = build_estimator(name, parameters)
        started = perf_counter()
        try:
            _fit(estimator, prepared.X_train, prepared.y_train, weights)
            elapsed = perf_counter() - started
            probabilities, classes = positive_probabilities(
                estimator, prepared.X_validation, positive_label
            )
            selected = select_threshold(
                prepared.y_validation,
                probabilities,
                classes,
                positive_label,
                threshold_settings,
                multiclass_predictions=predicted_labels(
                    estimator,
                    prepared.X_validation,
                    positive_label,
                    threshold_settings.default_threshold,
                ),
            )
        except Exception as exc:
            skipped.append(SkippedModel(name, f"Candidate could not be fitted/evaluated: {exc}"))
            continue
        runs.append(
            ModelRun(
                model_name=name,
                parameters={**estimator.get_params(deep=False)},
                random_state=settings.random_state,
                training_seconds=elapsed,
                threshold=selected.threshold,
                validation_metrics=selected.validation_metrics,
                tuning=tuning,
            )
        )
        estimators[name] = estimator

    if not runs:
        details = "; ".join(item.reason for item in skipped)
        raise AutoMLError(f"No candidate model completed successfully. {details}")
    selectable = [
        (metric_value(run.validation_metrics, settings.selection_metric), run.model_name, run)
        for run in runs
    ]
    selectable = [item for item in selectable if item[0] is not None]
    if not selectable:
        raise AutoMLError(
            f"Selection metric {settings.selection_metric!r} is undefined for every validation run."
        )
    value, selected_name, winner_run = max(selectable, key=lambda item: (item[0], item[1]))

    # Test labels and features are first accessed here, after the validation-only winner is fixed.
    unknown_test_classes = {str(value) for value in prepared.y_test} - set(train_classes)
    if unknown_test_classes:
        raise AutoMLError(
            f"Test labels contain classes absent from training: {sorted(unknown_test_classes)}."
        )
    winner = estimators[selected_name]
    test_probabilities, model_classes = positive_probabilities(
        winner, prepared.X_test, positive_label
    )
    test_labels = predicted_labels(winner, prepared.X_test, positive_label, winner_run.threshold)
    test_metrics = evaluate_predictions(
        prepared.y_test,
        test_labels,
        test_probabilities,
        model_classes,
        positive_label,
        winner_run.threshold,
    )
    bundle = ModelBundle(
        model_name=selected_name,
        estimator=winner,
        preprocessor=prepared.fitted_preprocessor,
        classes=model_classes,
        positive_label=positive_label,
        threshold=winner_run.threshold,
        model_parameters=winner_run.parameters,
        automl_config=settings,
        threshold_config=threshold_settings,
        random_state=settings.random_state,
        selection_metric=settings.selection_metric,
        validation_metrics=winner_run.validation_metrics,
        test_metrics=test_metrics,
        package_versions={"scikit-learn": sklearn.__version__, "numpy": np.__version__},
    )
    return AutoMLResult(
        model_bundle=bundle,
        candidate_runs=tuple(runs),
        skipped_models=tuple(skipped),
        selected_model=selected_name,
        selection_metric=settings.selection_metric,
        selection_value=float(value),
        test_metrics=test_metrics,
    )


def _fit(estimator: Any, features: Any, target: Any, weights: np.ndarray | None) -> None:
    if weights is None:
        estimator.fit(features, target)
    else:
        estimator.fit(features, target, sample_weight=weights)


def _is_sparse(features: Any) -> bool:
    return hasattr(features, "tocsr")
