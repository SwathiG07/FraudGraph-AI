"""Synthetic tests for bounded model explanations and diagnostics."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from fraudgraph.automl import AutoMLConfig, train_and_compare
from fraudgraph.explainability import (
    ExplainabilityConfig,
    ExplainabilityError,
    OptionalExplainabilityDependencyError,
    PermutationConfig,
    diagnose_partition,
    diagnose_raw_dataset,
    explain_global,
    explain_local,
    permutation_importance,
)
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing import PreprocessingConfig, SplitConfig, prepare_dataset


@pytest.fixture
def trained():
    rows = []
    for index in range(90):
        label = int(index % 9 == 0)
        rows.append((str(index % 13 + label * 9), "review" if label else "routine", str(label)))
    dataset = TabularDataset(
        "synthetic-xai.csv", ("amount", "channel", "label"), tuple(rows), 0, "csv"
    )
    prepared = prepare_dataset(
        dataset,
        "label",
        PreprocessingConfig(max_categories_per_feature=None),
        SplitConfig(strategy="stratified", random_state=19),
    )
    result = train_and_compare(
        prepared,
        AutoMLConfig(candidate_models=("logistic_regression",), random_state=13),
    )
    training = TabularDataset(
        source_name=dataset.source_name,
        columns=dataset.columns,
        rows=tuple(dataset.rows[index] for index in prepared.split.train_indices),
        size_bytes=0,
        file_format="csv",
    )
    return dataset, prepared, result.model_bundle, training


def test_local_global_shap_align_one_hot_features_and_do_not_refit(trained, monkeypatch):
    dataset, _, bundle, background = trained
    monkeypatch.setattr(
        bundle.preprocessor,
        "fit",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("refit called")),
    )
    settings = ExplainabilityConfig(background_size=12, max_explanation_samples=8)
    local = explain_local(
        bundle,
        dataset,
        0,
        background,
        partition="validation",
        background_partition="training",
        config=settings,
    )
    assert local.dataset_partition == "validation"
    assert local.predicted_probability == pytest.approx(
        bundle.predict(
            TabularDataset(
                dataset.source_name, dataset.columns[:2], (dataset.rows[0][:2],), 0, "csv"
            )
        )
        .predictions[0]
        .positive_probability
    )
    assert all(
        item.direction
        == (
            "positive"
            if item.contribution > 0
            else "negative"
            if item.contribution < 0
            else "neutral"
        )
        for item in local.contributions
    )
    assert any(item.feature.startswith("categorical__channel_") for item in local.contributions)
    global_result = explain_global(
        bundle,
        dataset,
        background,
        partition="test",
        background_partition="training",
        config=settings,
    )
    assert global_result.sample_count == 8
    assert global_result.background_count == 12
    assert global_result.ranked_importance
    assert global_result.ranked_importance[0].original_feature in {"amount", "channel"}


def test_validation_permutation_importance_is_reproducible_and_uses_transformed_names(trained):
    _, prepared, bundle, _ = trained
    config = PermutationConfig(repeats=2, random_state=7, max_features=10)
    first = permutation_importance(bundle, prepared, config)
    second = permutation_importance(bundle, prepared, config)
    assert first == second
    assert first.dataset_partition == "validation"
    assert first.baseline_score is not None
    assert all(item.mean_score_drop is not None for item in first.results)
    changed_test = type(prepared)(
        prepared.X_train,
        prepared.X_validation,
        prepared.X_test,
        prepared.y_train,
        prepared.y_validation,
        np.asarray(["1" if value == "0" else "0" for value in prepared.y_test]),
        prepared.split,
        prepared.manifest,
        prepared.fitted_preprocessor,
        prepared.class_weights,
    )
    assert permutation_importance(bundle, changed_test, config) == first


def test_diagnostics_return_curves_calibration_confusion_and_errors(trained):
    dataset, prepared, bundle, _ = trained
    report = diagnose_partition(bundle, prepared, "test", raw_dataset=dataset)
    assert report.dataset_partition == "test"
    assert report.confusion_matrix == tuple(map(tuple, report.metrics["confusion_matrix"]))
    assert report.precision_recall_curve
    assert report.roc_curve
    assert report.calibration_curve
    assert report.brier_score is not None
    assert report.error_summary["grouped_feature_summary_available"]
    assert all("label" not in case.feature_values for case in report.false_positives)
    raw_report = diagnose_raw_dataset(bundle, dataset, "label", "inference")
    assert raw_report.sample_count == dataset.row_count
    no_alerts = diagnose_partition(replace(bundle, threshold=1.0), prepared, "test", dataset)
    assert no_alerts.false_negatives
    all_alerts = diagnose_partition(replace(bundle, threshold=0.0), prepared, "test", dataset)
    assert all_alerts.false_positives


def test_tree_explainer_and_non_default_positive_class(trained):
    dataset, prepared, _, background = trained
    forest = train_and_compare(
        prepared,
        AutoMLConfig(candidate_models=("random_forest",), random_state=13),
    ).model_bundle
    tree_local = explain_local(
        forest,
        dataset,
        0,
        background,
        config=ExplainabilityConfig(background_size=8),
    )
    assert tree_local.output_scale == "probability"
    assert tree_local.contributions

    class_zero_model = train_and_compare(
        prepared,
        AutoMLConfig(
            candidate_models=("logistic_regression",), positive_label="0", random_state=13
        ),
    ).model_bundle
    zero_local = explain_local(
        class_zero_model,
        dataset,
        0,
        background,
        config=ExplainabilityConfig(background_size=8),
    )
    assert zero_local.positive_label == "0"
    assert zero_local.predicted_probability == pytest.approx(
        class_zero_model.predict(
            TabularDataset(
                dataset.source_name, dataset.columns[:2], (dataset.rows[0][:2],), 0, "csv"
            )
        )
        .predictions[0]
        .positive_probability
    )
    with pytest.raises(ExplainabilityError, match="HistGradientBoosting"):
        explain_local(
            replace(class_zero_model, model_name="hist_gradient_boosting"),
            dataset,
            0,
            background,
        )


def test_single_class_diagnostics_and_permutation_are_safe(trained):
    _, prepared, bundle, _ = trained
    one_class = type(prepared)(
        X_train=prepared.X_train,
        X_validation=prepared.X_validation,
        X_test=prepared.X_test,
        y_train=prepared.y_train,
        y_validation=np.asarray(["0"] * len(prepared.y_validation), dtype=object),
        y_test=prepared.y_test,
        split=prepared.split,
        manifest=prepared.manifest,
        fitted_preprocessor=prepared.fitted_preprocessor,
        class_weights=prepared.class_weights,
    )
    report = diagnose_partition(bundle, one_class, "validation")
    assert report.metrics["roc_auc"] is None
    assert report.metrics["average_precision"] is None
    assert report.roc_curve == ()
    importance = permutation_importance(bundle, one_class, PermutationConfig(repeats=1))
    assert importance.baseline_score is None
    assert all(item.mean_score_drop is None for item in importance.results)


def test_shap_optional_dependency_error_is_clear(trained):
    dataset, _, bundle, background = trained
    with patch(
        "fraudgraph.explainability.shap_explanations.importlib.util.find_spec", return_value=None
    ):
        with pytest.raises(OptionalExplainabilityDependencyError, match="install"):
            explain_local(bundle, dataset, 0, background)
    raw_row = TabularDataset(
        dataset.source_name, dataset.columns[:2], (dataset.rows[0][:2],), 0, "csv"
    )
    assert bundle.predict(raw_row).predictions


def test_invalid_row_and_missing_diagnostic_target_are_rejected(trained):
    dataset, _, bundle, background = trained
    with pytest.raises(ExplainabilityError, match="row_index"):
        explain_local(bundle, dataset, dataset.row_count, background)
    with pytest.raises(ExplainabilityError, match="Target column"):
        diagnose_raw_dataset(bundle, dataset, "missing", "test")
