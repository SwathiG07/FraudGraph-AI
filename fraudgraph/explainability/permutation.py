"""Validation-only permutation importance without refitting or mutating the model."""

import numpy as np
from scipy.sparse import hstack

from fraudgraph.automl.evaluation import evaluate_predictions
from fraudgraph.automl.model import ModelBundle
from fraudgraph.automl.utils import positive_probabilities, predicted_labels
from fraudgraph.explainability.config import PermutationConfig
from fraudgraph.explainability.errors import ExplainabilityError
from fraudgraph.explainability.schemas import (
    PermutationImportance,
    PermutationImportanceResult,
)
from fraudgraph.preprocessing.schemas import PreprocessedData


def permutation_importance(
    bundle: ModelBundle,
    prepared: PreprocessedData,
    config: PermutationConfig | None = None,
) -> PermutationImportanceResult:
    """Measure score drop on Phase 2 validation rows; test rows are never accessed."""
    settings = config or PermutationConfig()
    if prepared.split.target_task != "classification":
        raise ExplainabilityError("Permutation importance currently requires classification data.")
    feature_names = prepared.manifest.metadata.transformed_feature_names
    feature_count = min(len(feature_names), settings.max_features)
    if feature_count < 1:
        raise ExplainabilityError(
            "No transformed features are available for permutation importance."
        )
    y = np.asarray([str(value) for value in prepared.y_validation], dtype=object)
    positive = y == bundle.positive_label
    if settings.metric in {"average_precision", "roc_auc"} and np.unique(positive).size < 2:
        results = tuple(
            PermutationImportance(
                feature_names[i], _original_name(bundle, feature_names[i]), None, None
            )
            for i in range(feature_count)
        )
        return PermutationImportanceResult(
            model_name=bundle.model_name,
            dataset_partition="validation",
            metric=settings.metric,
            baseline_score=None,
            repeat_count=settings.repeats,
            results=results,
            note=(
                "Ranking metric is undefined because validation contains one class; "
                "no score drops were fabricated."
            ),
        )

    def scorer(estimator, features, labels):
        probabilities, classes = positive_probabilities(estimator, features, bundle.positive_label)
        predicted = predicted_labels(estimator, features, bundle.positive_label, bundle.threshold)
        metrics = evaluate_predictions(
            labels,
            predicted,
            probabilities,
            classes,
            bundle.positive_label,
            bundle.threshold,
        )
        value = getattr(metrics, settings.metric)
        if value is None:
            raise ExplainabilityError(f"Permutation metric {settings.metric} is undefined.")
        return float(value)

    try:
        importances = np.zeros((feature_count, settings.repeats), dtype=np.float64)
        generator = np.random.default_rng(settings.random_state)
        original = prepared.X_validation
        baseline = float(scorer(bundle.estimator, original, y))
        sparse = hasattr(original, "tocsr")
        base_matrix = original.tocsr(copy=True) if sparse else np.asarray(original)
        for feature_index in range(feature_count):
            for repeat in range(settings.repeats):
                if sparse:
                    shuffled_column = base_matrix[:, feature_index][
                        generator.permutation(base_matrix.shape[0]), :
                    ]
                    shuffled = hstack(
                        (
                            base_matrix[:, :feature_index],
                            shuffled_column,
                            base_matrix[:, feature_index + 1 :],
                        ),
                        format="csr",
                    )
                else:
                    shuffled = base_matrix.copy()
                    shuffled_column = base_matrix[:, feature_index].copy()
                    shuffled_column = shuffled_column[generator.permutation(len(shuffled_column))]
                    shuffled[:, feature_index] = shuffled_column
                importances[feature_index, repeat] = baseline - scorer(
                    bundle.estimator, shuffled, y
                )
    except Exception as exc:
        raise ExplainabilityError(f"Validation permutation importance failed: {exc}") from exc
    names = feature_names[:feature_count]
    originals = tuple(_original_name(bundle, name) for name in names)
    rows = tuple(
        PermutationImportance(
            feature=name,
            original_feature=original,
            mean_score_drop=float(np.mean(importances[index])),
            standard_deviation=float(np.std(importances[index])),
        )
        for index, (name, original) in enumerate(zip(names, originals, strict=True))
    )
    rows = tuple(sorted(rows, key=lambda item: (-item.mean_score_drop, item.feature)))
    note = "Computed on validation data only; correlated features can share or mask importance."
    if feature_count < len(feature_names):
        note += f" Evaluated the first {feature_count} transformed features due to max_features."
    return PermutationImportanceResult(
        model_name=bundle.model_name,
        dataset_partition="validation",
        metric=settings.metric,
        baseline_score=baseline,
        repeat_count=settings.repeats,
        results=rows,
        note=note,
    )


def _original_name(bundle: ModelBundle, transformed_name: str) -> str:
    features = bundle.preprocessor.manifest.metadata.input_features
    match = next(
        (
            feature
            for feature in features
            if transformed_name.endswith("__" + feature)
            or transformed_name.startswith("categorical__" + feature + "_")
        ),
        None,
    )
    return match or transformed_name.split("__", 1)[-1]
