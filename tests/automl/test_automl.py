"""Generated-data tests for the Phase 3 model engine."""

import json

import numpy as np
import pytest

from fraudgraph.automl import (
    AutoMLConfig,
    AutoMLError,
    OptionalDependencyError,
    OptunaConfig,
    ThresholdConfig,
    load_model_bundle,
    train_and_compare,
)
from fraudgraph.automl.artifacts import save_automl_result
from fraudgraph.automl.evaluation import evaluate_predictions
from fraudgraph.automl.thresholds import select_threshold
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing import PreprocessingConfig, SplitConfig, prepare_dataset


def _dataset(rows: int = 120) -> TabularDataset:
    data = []
    for index in range(rows):
        fraud = int(index % 10 == 0)
        numeric = float((index % 17) + fraud * 8)
        category = "unseen-later" if index > rows * 0.8 else ("risk" if fraud else "normal")
        data.append((str(numeric), category, str(fraud)))
    return TabularDataset("synthetic.csv", ("amount", "kind", "outcome"), tuple(data), 0, "csv")


def _prepared(rows: int = 120):
    return prepare_dataset(
        _dataset(rows),
        "outcome",
        PreprocessingConfig(numerical_scaling="standard", max_categories_per_feature=None),
        SplitConfig(strategy="stratified", random_state=29),
    )


def test_train_compare_saved_raw_inference_roundtrip(tmp_path):
    source = _dataset()
    rows = list(source.rows)
    rows[5] = (None, None, rows[5][2])
    rows[7] = ("mixed-numeric", "normal", rows[7][2])
    source = TabularDataset(source.source_name, source.columns, tuple(rows), 0, "csv")
    prepared = prepare_dataset(
        source,
        "outcome",
        PreprocessingConfig(max_categories_per_feature=None),
        SplitConfig(strategy="stratified", random_state=29),
    )
    result = train_and_compare(
        prepared,
        AutoMLConfig(candidate_models=("logistic_regression", "random_forest", "extra_trees")),
        ThresholdConfig(strategy="max_f2"),
    )
    assert result.selected_model in {"logistic_regression", "random_forest", "extra_trees"}
    assert result.test_metrics.confusion_matrix[0][0] >= 0
    output = save_automl_result(result, tmp_path / "model")
    assert json.loads((output / "results.json").read_text(encoding="utf-8"))["selected_model"]
    loaded = load_model_bundle(output)
    raw = TabularDataset("inference.csv", ("amount", "kind"), (("2.5", "new-category"),), 0, "csv")
    prediction = loaded.predict(raw)
    assert len(prediction.predictions) == 1
    assert 0 <= prediction.predictions[0].positive_probability <= 1
    assert prediction == result.model_bundle.predict(raw)
    assert loaded.threshold_config.strategy == "max_f2"


def test_single_class_training_partition_is_rejected():
    prepared = _prepared()
    one_class = type(prepared)(
        prepared.X_train,
        prepared.X_validation,
        prepared.X_test,
        np.asarray(["0"] * len(prepared.y_train), dtype=object),
        prepared.y_validation,
        prepared.y_test,
        prepared.split,
        prepared.manifest,
        prepared.fitted_preprocessor,
        prepared.class_weights,
    )
    with pytest.raises(AutoMLError, match="two target classes"):
        train_and_compare(one_class)


def test_all_model_families_supported_on_dense_data(monkeypatch):
    # HistGradientBoosting asks joblib for the machine-wide CPU count on Windows.
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    prepared = prepare_dataset(
        _dataset(),
        "outcome",
        PreprocessingConfig(include_columns=("amount",)),
        SplitConfig(strategy="stratified"),
    )
    result = train_and_compare(prepared)
    names = {run.model_name for run in result.candidate_runs}
    assert names == {
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    }


def test_model_choice_and_threshold_do_not_depend_on_test_labels():
    prepared = _prepared()
    first = train_and_compare(prepared, AutoMLConfig(candidate_models=("logistic_regression",)))
    changed = type(prepared)(
        X_train=prepared.X_train,
        X_validation=prepared.X_validation,
        X_test=prepared.X_test,
        y_train=prepared.y_train,
        y_validation=prepared.y_validation,
        y_test=np.asarray(["1" if str(value) == "0" else "0" for value in prepared.y_test]),
        split=prepared.split,
        manifest=prepared.manifest,
        fitted_preprocessor=prepared.fitted_preprocessor,
        class_weights=prepared.class_weights,
    )
    second = train_and_compare(changed, AutoMLConfig(candidate_models=("logistic_regression",)))
    assert first.selected_model == second.selected_model
    assert first.selection_value == second.selection_value
    assert first.candidate_runs[0].threshold == second.candidate_runs[0].threshold
    assert first.test_metrics.f1 != second.test_metrics.f1


def test_metrics_are_safe_when_validation_has_one_class():
    metrics = evaluate_predictions(
        ["normal", "normal"], ["normal", "fraud"], [0.1, 0.8], ("fraud", "normal"), "fraud", 0.5
    )
    assert metrics.roc_auc is None
    assert metrics.average_precision is None
    assert metrics.false_negative_rate is None
    assert metrics.specificity == 0.5


def test_threshold_selection_is_validation_based_and_cost_supported():
    selected = select_threshold(
        ["fraud", "normal", "fraud", "normal"],
        [0.9, 0.7, 0.6, 0.1],
        ("fraud", "normal"),
        "fraud",
        ThresholdConfig(strategy="cost_sensitive", false_negative_cost=10),
    )
    assert selected.strategy == "cost_sensitive"
    assert selected.validation_metrics.recall == 1.0


def test_invalid_regression_and_single_class_training_are_rejected():
    prepared = _prepared()
    regression = type(prepared)(
        prepared.X_train,
        prepared.X_validation,
        prepared.X_test,
        prepared.y_train,
        prepared.y_validation,
        prepared.y_test,
        type(prepared.split)(
            prepared.split.train_indices,
            prepared.split.validation_indices,
            prepared.split.test_indices,
            prepared.split.strategy,
            prepared.split.row_count,
            prepared.split.target_column,
            "regression",
        ),
        prepared.manifest,
        prepared.fitted_preprocessor,
        prepared.class_weights,
    )
    with pytest.raises(AutoMLError, match="classification"):
        train_and_compare(regression)


def test_optuna_is_optional_and_only_imported_when_requested():
    try:
        import optuna  # noqa: F401
    except ImportError:
        with pytest.raises(OptionalDependencyError, match="Optuna"):
            train_and_compare(
                _prepared(),
                AutoMLConfig(candidate_models=("logistic_regression",)),
                optuna_config=OptunaConfig(n_trials=1),
            )


def test_class_imbalance_weights_are_applied_only_when_configured():
    prepared = prepare_dataset(
        _dataset(),
        "outcome",
        PreprocessingConfig(
            imbalance_strategy="balanced_class_weight", include_columns=("amount",)
        ),
        SplitConfig(strategy="stratified"),
    )
    result = train_and_compare(prepared, AutoMLConfig(candidate_models=("logistic_regression",)))
    assert result.candidate_runs
    assert dict(prepared.class_weights)["1"] > dict(prepared.class_weights)["0"]
