"""Leakage-focused tests for splitting and scikit-learn preprocessing."""

from pathlib import Path

import numpy as np
import pytest

from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing import (
    FittedPreprocessor,
    PreprocessingConfig,
    PreprocessingError,
    SplitConfig,
    prepare_dataset,
    split_dataset,
)


def make_dataset(columns: tuple[str, ...], rows: list[tuple[str | None, ...]]) -> TabularDataset:
    return TabularDataset("generated.csv", columns, tuple(rows), 0, "csv")


def dense(matrix: object) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_training_only_fit_handles_missing_values_and_unseen_categories() -> None:
    dataset = make_dataset(
        ("amount", "kind", "label"),
        [
            ("1", "card", "no"),
            ("3", "cash", "yes"),
            ("3", "card", "no"),
            ("5", "cash", "yes"),
            (None, "wire", "no"),
        ],
    )
    preprocessor = FittedPreprocessor().fit(dataset, "label", (0, 1, 2, 3))

    inference_data = make_dataset(("amount", "kind"), [(None, "wire")])
    transformed = dense(preprocessor.transform(inference_data))
    numeric_imputer = (
        preprocessor.pipeline.named_steps["columns"]
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )
    numeric_scaler = (
        preprocessor.pipeline.named_steps["columns"]
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )
    feature_names = preprocessor.manifest.metadata.transformed_feature_names

    assert numeric_imputer.statistics_[0] == pytest.approx(3.0)
    assert numeric_scaler.mean_[0] == pytest.approx(3.0)
    assert "wire" not in " ".join(feature_names)
    assert transformed.shape == (1, len(feature_names))
    assert transformed[0, feature_names.index("numeric__amount")] == pytest.approx(0.0)
    categorical_positions = [
        index for index, name in enumerate(feature_names) if name.startswith("categorical__")
    ]
    assert transformed[0, categorical_positions].sum() == 0
    assert preprocessor.manifest.metadata.training_indices == (0, 1, 2, 3)


def test_mixed_numeric_value_at_inference_uses_training_imputer() -> None:
    dataset = make_dataset(
        ("amount", "label"),
        [("1", "no"), ("3", "yes"), ("5", "no"), ("7", "yes"), ("unknown", "no")],
    )
    preprocessor = FittedPreprocessor().fit(dataset, "label", (0, 1, 2, 3))

    transformed = dense(preprocessor.transform(dataset, (4,)))

    assert transformed.shape[0] == 1
    assert transformed[0, 0] == pytest.approx(0.0)


def test_categorical_missing_values_use_training_fitted_imputation() -> None:
    dataset = make_dataset(
        ("kind", "label"),
        [("card", "no"), ("cash", "yes"), (None, "no"), ("card", "yes"), (None, "no")],
    )
    preprocessor = FittedPreprocessor().fit(dataset, "label", (0, 1, 2, 3))

    transformed = dense(preprocessor.transform(dataset, (4,)))
    categorical_pipeline = preprocessor.pipeline.named_steps["columns"].named_transformers_[
        "categorical"
    ]

    assert categorical_pipeline.named_steps["imputer"].statistics_[0] == "card"
    feature_names = preprocessor.manifest.metadata.transformed_feature_names
    assert transformed[0, feature_names.index("categorical__kind_card")] == 1


def test_preprocessing_manifest_and_fitted_artifact_reproduce_inference(tmp_path: Path) -> None:
    dataset = make_dataset(
        ("amount", "kind", "label"),
        [
            (str(index), "card" if index % 2 else "cash", "yes" if index % 2 else "no")
            for index in range(8)
        ],
    )
    preprocessor = FittedPreprocessor().fit(dataset, "label", (0, 1, 2, 3, 4, 5))
    artifact_path = tmp_path / "artifacts" / "preprocessor.joblib"
    preprocessor.save(artifact_path)

    loaded = FittedPreprocessor.load(artifact_path)

    assert loaded.manifest.to_dict() == preprocessor.manifest.to_dict()
    np.testing.assert_allclose(
        dense(loaded.transform(dataset, (6, 7))),
        dense(preprocessor.transform(dataset, (6, 7))),
    )


def test_feature_filtering_records_constant_and_explicitly_excluded_columns() -> None:
    dataset = make_dataset(
        ("amount", "constant", "ignored", "label"),
        [(str(index), "same", str(index), "yes" if index % 2 else "no") for index in range(10)],
    )
    config = PreprocessingConfig(exclude_columns=("ignored",))

    result = prepare_dataset(dataset, "label", config)

    dropped = {item.name: item.reason for item in result.manifest.metadata.dropped_features}
    assert dropped == {
        "constant": "constant in training rows",
        "ignored": "explicitly excluded by configuration",
    }
    assert result.manifest.metadata.input_features == ("amount",)


def test_include_filter_and_variance_filter_drops_are_recorded() -> None:
    rows = [("common", "keep", "yes" if index % 2 else "no") for index in range(90)]
    rows.extend(("rare", "keep", "yes" if index % 2 else "no") for index in range(9))
    rows.append(("very_rare", "keep", "yes"))
    dataset = make_dataset(("kind", "extra", "label"), rows)
    processor = FittedPreprocessor(
        PreprocessingConfig(include_columns=("kind",), variance_threshold=0.02)
    ).fit(dataset, "label", tuple(range(len(rows))))

    dropped = {item.name: item.reason for item in processor.manifest.metadata.dropped_features}

    assert dropped["extra"] == "not selected by the explicit include_columns setting"
    assert any("below variance threshold" in reason for reason in dropped.values())


def test_stratified_three_way_split_preserves_imbalanced_classes() -> None:
    dataset = make_dataset(
        ("value", "label"),
        [(str(index), "rare" if index < 5 else "common") for index in range(50)],
    )

    result = prepare_dataset(
        dataset,
        "label",
        PreprocessingConfig(imbalance_strategy="balanced_class_weight"),
    )

    assert result.split.strategy == "stratified"
    assert len(result.split.train_indices) == 34
    assert len(result.split.validation_indices) == 8
    assert len(result.split.test_indices) == 8
    assert set(result.y_train) == {"common", "rare"}
    assert set(result.y_validation) == {"common", "rare"}
    assert set(result.y_test) == {"common", "rare"}
    assert dict(result.class_weights)["rare"] > dict(result.class_weights)["common"]
    assert len(result.manifest.metadata.training_indices) == len(result.split.train_indices)


def test_class_weighting_is_not_applied_unless_configured() -> None:
    dataset = make_dataset(
        ("amount", "label"),
        [(str(index), "yes" if index % 2 else "no") for index in range(20)],
    )

    result = prepare_dataset(dataset, "label")

    assert result.class_weights == ()


def test_stratification_reports_rare_class_small_dataset() -> None:
    dataset = make_dataset(
        ("value", "label"),
        [(str(index), "rare" if index == 0 else "common") for index in range(12)],
    )

    with pytest.raises(PreprocessingError, match="at least three rows per class"):
        split_dataset(dataset, "label", SplitConfig(strategy="stratified"))


def test_chronological_split_keeps_partitions_in_time_order() -> None:
    rows = [
        (f"2026-01-{day:02d}", str(day), "yes" if day % 2 else "no") for day in range(10, 0, -1)
    ]
    dataset = make_dataset(("created_at", "amount", "label"), rows)
    settings = SplitConfig(
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        strategy="chronological",
        timestamp_column="created_at",
    )

    split = split_dataset(dataset, "label", settings)
    last_train = dataset.rows[split.train_indices[-1]][0]
    first_validation = dataset.rows[split.validation_indices[0]][0]
    last_validation = dataset.rows[split.validation_indices[-1]][0]
    first_test = dataset.rows[split.test_indices[0]][0]

    assert last_train < first_validation <= last_validation < first_test
    assert split.strategy == "chronological"


def test_chronological_split_requires_valid_complete_timestamps() -> None:
    dataset = make_dataset(
        ("when", "value", "label"),
        [("2026-01-01", "1", "a"), (None, "2", "b"), ("invalid", "3", "a")],
    )
    config = SplitConfig(strategy="chronological", timestamp_column="when")

    with pytest.raises(PreprocessingError, match="valid timestamp"):
        split_dataset(dataset, "label", config)


def test_small_datasets_and_missing_targets_fail_clearly() -> None:
    too_small = make_dataset(("x", "label"), [("1", "a"), ("2", "b")])
    with pytest.raises(PreprocessingError, match="At least three rows"):
        split_dataset(too_small, "label")

    missing_target = make_dataset(("x", "label"), [("1", "a"), ("2", None), ("3", "b")])
    with pytest.raises(PreprocessingError, match="missing labels"):
        split_dataset(missing_target, "label")


def test_inference_rejects_unexpected_columns_instead_of_dropping_them() -> None:
    training = make_dataset(
        ("amount", "label"), [(str(index), "yes" if index % 2 else "no") for index in range(8)]
    )
    preprocessor = FittedPreprocessor().fit(training, "label", (0, 1, 2, 3, 4, 5))
    new_schema = make_dataset(("amount", "new_feature"), [("2", "important")])

    with pytest.raises(PreprocessingError, match="Unexpected input columns"):
        preprocessor.transform(new_schema)


def test_preprocessor_requires_fit_before_transform() -> None:
    dataset = make_dataset(("x", "label"), [("1", "a"), ("2", "b"), ("3", "a")])
    preprocessor = FittedPreprocessor()

    with pytest.raises(PreprocessingError, match="Fit the preprocessor"):
        preprocessor.transform(dataset)
