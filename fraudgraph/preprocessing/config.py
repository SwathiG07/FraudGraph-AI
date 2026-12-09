"""Validated preprocessing and data-splitting configuration."""

import math
from dataclasses import dataclass
from typing import Literal

ScalingStrategy = Literal["standard", "minmax", "none"]
ImputationStrategy = Literal["mean", "median", "most_frequent"]
CategoricalImputationStrategy = Literal["most_frequent", "constant"]
SplitStrategy = Literal["auto", "random", "stratified", "chronological"]
ImbalanceStrategy = Literal["none", "balanced_class_weight"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Reproducible settings for imputation, encoding, scaling, and filtering."""

    numerical_imputation: ImputationStrategy = "median"
    categorical_imputation: CategoricalImputationStrategy = "most_frequent"
    categorical_missing_value: str = "__FRAUDGRAPH_MISSING__"
    numerical_scaling: ScalingStrategy = "standard"
    max_categories_per_feature: int | None = 100
    drop_constant_features: bool = True
    include_columns: tuple[str, ...] | None = None
    exclude_columns: tuple[str, ...] = ()
    variance_threshold: float | None = 0.0
    imbalance_strategy: ImbalanceStrategy = "none"

    def __post_init__(self) -> None:
        if self.numerical_imputation not in {"mean", "median", "most_frequent"}:
            raise ValueError("unsupported numerical imputation strategy")
        if self.categorical_imputation not in {"most_frequent", "constant"}:
            raise ValueError("unsupported categorical imputation strategy")
        if not self.categorical_missing_value:
            raise ValueError("categorical_missing_value must not be empty")
        if self.numerical_scaling not in {"standard", "minmax", "none"}:
            raise ValueError("unsupported numerical scaling strategy")
        if self.max_categories_per_feature is not None and (
            type(self.max_categories_per_feature) is not int or self.max_categories_per_feature < 2
        ):
            raise ValueError("max_categories_per_feature must be at least two or None")
        if self.variance_threshold is not None and (
            not math.isfinite(self.variance_threshold) or self.variance_threshold < 0
        ):
            raise ValueError("variance_threshold must be finite and non-negative or None")
        if self.imbalance_strategy not in {"none", "balanced_class_weight"}:
            raise ValueError("unsupported class-imbalance strategy")
        if self.include_columns is not None and len(set(self.include_columns)) != len(
            self.include_columns
        ):
            raise ValueError("include_columns must not contain duplicates")
        if len(set(self.exclude_columns)) != len(self.exclude_columns):
            raise ValueError("exclude_columns must not contain duplicates")
        if set(self.include_columns or ()) & set(self.exclude_columns):
            raise ValueError("a column cannot be both included and excluded")


@dataclass(frozen=True)
class SplitConfig:
    """Train/validation/test proportions and partitioning strategy."""

    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    strategy: SplitStrategy = "auto"
    random_state: int = 42
    timestamp_column: str | None = None

    def __post_init__(self) -> None:
        fractions = (self.train_fraction, self.validation_fraction, self.test_fraction)
        if any(not math.isfinite(value) or value <= 0 or value >= 1 for value in fractions):
            raise ValueError("all split fractions must be finite and between zero and one")
        if not math.isclose(sum(fractions), 1.0, abs_tol=1e-8):
            raise ValueError("train, validation, and test fractions must sum to one")
        if self.strategy not in {"auto", "random", "stratified", "chronological"}:
            raise ValueError("unsupported split strategy")
        if type(self.random_state) is not int:
            raise ValueError("random_state must be an integer")
        if self.strategy == "chronological" and not self.timestamp_column:
            raise ValueError("timestamp_column is required for chronological splitting")
