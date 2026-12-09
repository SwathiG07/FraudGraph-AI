"""Validated metadata and result schemas for preprocessing."""

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from fraudgraph.preprocessing.config import PreprocessingConfig


@dataclass(frozen=True)
class DataSplit:
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    strategy: Literal["random", "stratified", "chronological"]
    row_count: int
    target_column: str
    target_task: Literal["classification", "regression", "unknown"]
    timestamp_column: str | None = None

    def __post_init__(self) -> None:
        partitions = (self.train_indices, self.validation_indices, self.test_indices)
        if self.row_count < 3 or any(not partition for partition in partitions):
            raise ValueError("a data split requires at least one row in every partition")
        combined = self.train_indices + self.validation_indices + self.test_indices
        if len(combined) != self.row_count or set(combined) != set(range(self.row_count)):
            raise ValueError("split indices must partition every row exactly once")
        if self.strategy == "chronological" and not self.timestamp_column:
            raise ValueError("chronological splits require a timestamp column")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DroppedFeature:
    name: str
    reason: str


@dataclass(frozen=True)
class FeatureMetadata:
    target_column: str
    input_features: tuple[str, ...]
    input_types: tuple[tuple[str, str], ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    datetime_features: tuple[str, ...]
    dropped_features: tuple[DroppedFeature, ...]
    transformed_feature_names: tuple[str, ...]
    training_row_count: int
    training_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.target_column or self.training_row_count <= 0:
            raise ValueError("feature metadata requires a target and training rows")
        if self.training_row_count != len(self.training_indices):
            raise ValueError("training row count does not match training indices")
        if not self.input_features or not self.transformed_feature_names:
            raise ValueError("feature metadata must describe input and transformed features")


@dataclass(frozen=True)
class PreprocessingManifest:
    version: int
    config: PreprocessingConfig
    metadata: FeatureMetadata

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError("unsupported preprocessing manifest version")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PreprocessedData:
    X_train: Any
    X_validation: Any
    X_test: Any
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    split: DataSplit
    manifest: PreprocessingManifest
    fitted_preprocessor: Any
    class_weights: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        expected = (
            len(self.split.train_indices),
            len(self.split.validation_indices),
            len(self.split.test_indices),
        )
        actual = (
            self.X_train.shape[0],
            self.X_validation.shape[0],
            self.X_test.shape[0],
        )
        if actual != expected:
            raise ValueError("transformed feature rows do not match the data split")
        if (
            len(self.y_train),
            len(self.y_validation),
            len(self.y_test),
        ) != expected:
            raise ValueError("target rows do not match the data split")
        if not getattr(self.fitted_preprocessor, "is_fitted", False):
            raise ValueError("preprocessed results must include their fitted inference pipeline")
