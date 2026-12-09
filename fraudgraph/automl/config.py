"""Validated configuration for model comparison, thresholds, and tuning."""

import math
from dataclasses import dataclass
from typing import Literal

ModelName = Literal[
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
]
ThresholdStrategy = Literal[
    "default",
    "max_f1",
    "max_f2",
    "min_fpr_at_min_recall",
    "cost_sensitive",
]
SelectionMetric = Literal[
    "average_precision",
    "f1",
    "f2",
    "recall",
    "precision",
    "roc_auc",
    "balanced_accuracy",
    "matthews_correlation",
]
TuningMetric = Literal[
    "average_precision",
    "f1",
    "f2",
    "recall",
    "precision",
    "roc_auc",
]

MODEL_NAMES: tuple[ModelName, ...] = (
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
)
SELECTION_METRICS: tuple[SelectionMetric, ...] = (
    "average_precision",
    "f1",
    "f2",
    "recall",
    "precision",
    "roc_auc",
    "balanced_accuracy",
    "matthews_correlation",
)


@dataclass(frozen=True)
class AutoMLConfig:
    """Small, reproducible model candidates and a validation selection metric."""

    candidate_models: tuple[ModelName, ...] = MODEL_NAMES
    selection_metric: SelectionMetric = "average_precision"
    random_state: int = 42
    positive_label: str | None = None
    use_preprocessing_class_weights: bool = True
    logistic_c: float = 1.0
    logistic_max_iter: int = 500
    tree_n_estimators: int = 100
    tree_max_depth: int | None = 12
    tree_min_samples_leaf: int = 2
    hist_max_iter: int = 100
    hist_learning_rate: float = 0.1
    hist_max_leaf_nodes: int = 15
    hist_l2_regularization: float = 0.0

    def __post_init__(self) -> None:
        if not self.candidate_models:
            raise ValueError("candidate_models must contain at least one model")
        if len(set(self.candidate_models)) != len(self.candidate_models):
            raise ValueError("candidate_models must not contain duplicates")
        if set(self.candidate_models) - set(MODEL_NAMES):
            raise ValueError("candidate_models contains an unsupported model name")
        if self.selection_metric not in SELECTION_METRICS:
            raise ValueError("unsupported model-selection metric")
        if type(self.random_state) is not int:
            raise ValueError("random_state must be an integer")
        if self.positive_label is not None and not self.positive_label:
            raise ValueError("positive_label must be a non-empty class label")
        if not math.isfinite(self.logistic_c) or self.logistic_c <= 0:
            raise ValueError("logistic_c must be finite and greater than zero")
        for value, name in (
            (self.logistic_max_iter, "logistic_max_iter"),
            (self.tree_n_estimators, "tree_n_estimators"),
            (self.tree_min_samples_leaf, "tree_min_samples_leaf"),
            (self.hist_max_iter, "hist_max_iter"),
            (self.hist_max_leaf_nodes, "hist_max_leaf_nodes"),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.tree_max_depth is not None and (
            type(self.tree_max_depth) is not int or self.tree_max_depth < 1
        ):
            raise ValueError("tree_max_depth must be a positive integer or None")
        if not math.isfinite(self.hist_learning_rate) or self.hist_learning_rate <= 0:
            raise ValueError("hist_learning_rate must be finite and positive")
        if not math.isfinite(self.hist_l2_regularization) or self.hist_l2_regularization < 0:
            raise ValueError("hist_l2_regularization must be finite and non-negative")


@dataclass(frozen=True)
class ThresholdConfig:
    """Validation-only decision threshold selection and optional error costs."""

    strategy: ThresholdStrategy = "default"
    default_threshold: float = 0.5
    minimum_recall: float = 0.8
    false_positive_cost: float = 1.0
    false_negative_cost: float = 5.0

    def __post_init__(self) -> None:
        if self.strategy not in {
            "default",
            "max_f1",
            "max_f2",
            "min_fpr_at_min_recall",
            "cost_sensitive",
        }:
            raise ValueError("unsupported threshold-selection strategy")
        if not math.isfinite(self.default_threshold) or not 0 <= self.default_threshold <= 1:
            raise ValueError("default_threshold must be in [0, 1]")
        if not math.isfinite(self.minimum_recall) or not 0 <= self.minimum_recall <= 1:
            raise ValueError("minimum_recall must be in [0, 1]")
        for value, name in (
            (self.false_positive_cost, "false_positive_cost"),
            (self.false_negative_cost, "false_negative_cost"),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.strategy == "cost_sensitive" and (
            self.false_positive_cost == 0 and self.false_negative_cost == 0
        ):
            raise ValueError("at least one cost must be greater than zero")


@dataclass(frozen=True)
class OptunaConfig:
    """Opt-in, validation-based hyperparameter search budget."""

    n_trials: int = 10
    timeout_seconds: float | None = None
    sampler_seed: int = 42
    metric: TuningMetric = "average_precision"

    def __post_init__(self) -> None:
        if type(self.n_trials) is not int or not 1 <= self.n_trials <= 1000:
            raise ValueError("n_trials must be between one and 1000")
        if self.timeout_seconds is not None and (
            not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive or None")
        if type(self.sampler_seed) is not int:
            raise ValueError("sampler_seed must be an integer")
        if self.metric not in {
            "average_precision",
            "f1",
            "f2",
            "recall",
            "precision",
            "roc_auc",
        }:
            raise ValueError("unsupported tuning metric")
