"""Validated resource and evaluation settings for explainability."""

from dataclasses import dataclass
from typing import Literal

ExplanationMetric = Literal["average_precision", "roc_auc", "f1", "recall", "precision"]


@dataclass(frozen=True)
class ExplainabilityConfig:
    background_size: int = 40
    max_explanation_samples: int = 50
    max_permutation_features: int = 500
    random_state: int = 42
    global_grouping: bool = True

    def __post_init__(self) -> None:
        for value, name in (
            (self.background_size, "background_size"),
            (self.max_explanation_samples, "max_explanation_samples"),
            (self.max_permutation_features, "max_permutation_features"),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.random_state) is not int:
            raise ValueError("random_state must be an integer")


@dataclass(frozen=True)
class PermutationConfig:
    metric: ExplanationMetric = "average_precision"
    repeats: int = 3
    random_state: int = 42
    max_features: int = 500

    def __post_init__(self) -> None:
        if self.metric not in {"average_precision", "roc_auc", "f1", "recall", "precision"}:
            raise ValueError("unsupported permutation-importance metric")
        for value, name in ((self.repeats, "repeats"), (self.max_features, "max_features")):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.random_state) is not int:
            raise ValueError("random_state must be an integer")
