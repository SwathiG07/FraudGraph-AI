"""Structured, visualization-ready results for XAI and diagnostics."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    original_feature: str
    value: float | str | None
    contribution: float
    direction: str


@dataclass(frozen=True)
class LocalExplanation:
    model_name: str
    dataset_partition: str
    row_index: int
    positive_label: str
    predicted_probability: float
    threshold: float
    predicted_class: str
    baseline_value: float
    output_scale: str
    contributions: tuple[FeatureContribution, ...]
    positive_contributors: tuple[FeatureContribution, ...]
    negative_contributors: tuple[FeatureContribution, ...]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GlobalImportance:
    feature: str
    original_feature: str
    mean_absolute_contribution: float
    mean_contribution: float


@dataclass(frozen=True)
class GlobalExplanation:
    model_name: str
    dataset_partition: str
    sample_count: int
    background_count: int
    output_scale: str
    ranked_importance: tuple[GlobalImportance, ...]
    feature_names: tuple[str, ...]
    contribution_values: tuple[tuple[float, ...], ...]
    feature_values: tuple[tuple[float | str | None, ...], ...]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PermutationImportance:
    feature: str
    original_feature: str
    mean_score_drop: float | None
    standard_deviation: float | None


@dataclass(frozen=True)
class PermutationImportanceResult:
    model_name: str
    dataset_partition: str
    metric: str
    baseline_score: float | None
    repeat_count: int
    results: tuple[PermutationImportance, ...]
    note: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CurvePoint:
    x: float
    y: float
    threshold: float | None = None


@dataclass(frozen=True)
class ErrorCase:
    row_index: int
    actual_label: str
    predicted_label: str
    positive_probability: float
    confidence: float
    error_type: str
    feature_values: dict[str, str | None]


@dataclass(frozen=True)
class DiagnosticReport:
    model_name: str
    dataset_partition: str
    sample_count: int
    metrics: dict[str, Any]
    precision_recall_curve: tuple[CurvePoint, ...]
    roc_curve: tuple[CurvePoint, ...]
    calibration_curve: tuple[CurvePoint, ...]
    brier_score: float | None
    probability_summary: dict[str, float]
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    false_positives: tuple[ErrorCase, ...]
    false_negatives: tuple[ErrorCase, ...]
    error_summary: dict[str, Any]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
