"""Validated, serialisable schemas for loaded datasets and profiles."""

from dataclasses import asdict, dataclass
from typing import Literal

ColumnKind = Literal["numerical", "categorical", "datetime", "unknown"]
TaskKind = Literal["classification", "regression", "unknown"]


@dataclass(frozen=True)
class TabularDataset:
    """In-memory, immutable representation of a validated tabular file."""

    source_name: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str | None, ...], ...]
    size_bytes: int
    file_format: Literal["csv"]

    def __post_init__(self) -> None:
        if not self.source_name:
            raise ValueError("source_name must not be empty")
        if not self.columns or any(not column for column in self.columns):
            raise ValueError("columns must contain non-empty names")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("columns must be unique")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must not be negative")
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("every row must match the column count")

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.columns)


@dataclass(frozen=True)
class ValueFrequency:
    value: str
    count: int
    proportion: float

    def __post_init__(self) -> None:
        if self.count < 0 or not 0 <= self.proportion <= 1:
            raise ValueError("value frequency count and proportion are out of range")


@dataclass(frozen=True)
class HistogramBin:
    lower: float
    upper: float
    count: int

    def __post_init__(self) -> None:
        if self.lower > self.upper or self.count < 0:
            raise ValueError("histogram bin boundaries or count are invalid")


@dataclass(frozen=True)
class NumericSummary:
    count: int
    minimum: float
    maximum: float
    mean: float
    median: float
    standard_deviation: float
    first_quartile: float
    third_quartile: float
    outlier_count: int
    histogram: tuple[HistogramBin, ...]

    def __post_init__(self) -> None:
        if self.count <= 0 or self.outlier_count < 0 or self.outlier_count > self.count:
            raise ValueError("numeric summary counts are invalid")
        if self.minimum > self.maximum:
            raise ValueError("numeric summary minimum exceeds maximum")


@dataclass(frozen=True)
class CategoricalSummary:
    count: int
    distinct_count: int
    top_values: tuple[ValueFrequency, ...]

    def __post_init__(self) -> None:
        if self.count < 0 or not 0 <= self.distinct_count <= self.count:
            raise ValueError("categorical summary counts are invalid")


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    inferred_type: ColumnKind
    count: int
    missing_count: int
    missing_percentage: float
    distinct_count: int
    distinct_ratio: float
    constant: bool
    high_cardinality: bool
    identifier_suggested: bool
    target_suggested: bool
    suggestion_reasons: tuple[str, ...]
    numeric: NumericSummary | None = None
    categorical: CategoricalSummary | None = None
    datetime_minimum: str | None = None
    datetime_maximum: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("column name must not be empty")
        if self.count < 0 or not 0 <= self.missing_count <= self.count:
            raise ValueError("column row and missing counts are invalid")
        if not 0 <= self.missing_percentage <= 100 or not 0 <= self.distinct_ratio <= 1:
            raise ValueError("column percentages and ratios are invalid")
        if not 0 <= self.distinct_count <= self.count - self.missing_count:
            raise ValueError("column distinct count is invalid")
        if (
            self.inferred_type == "numerical"
            and self.numeric is None
            and self.count > self.missing_count
        ):
            raise ValueError("non-empty numerical columns require numeric statistics")
        if (
            self.inferred_type == "categorical"
            and self.categorical is None
            and self.count > self.missing_count
        ):
            raise ValueError("non-empty categorical columns require category statistics")


@dataclass(frozen=True)
class TargetAnalysis:
    column_name: str
    task_type: TaskKind
    class_counts: tuple[ValueFrequency, ...]
    imbalance_ratio: float | None
    imbalance_detected: bool | None
    note: str

    def __post_init__(self) -> None:
        if not self.column_name:
            raise ValueError("target column name must not be empty")
        if self.imbalance_ratio is not None and self.imbalance_ratio < 1:
            raise ValueError("imbalance ratio must be at least one")


@dataclass(frozen=True)
class LeakageFinding:
    column_name: str
    explanation: str
    evidence: str

    def __post_init__(self) -> None:
        if not self.column_name or not self.explanation or not self.evidence:
            raise ValueError("leakage findings require a column, explanation, and evidence")


@dataclass(frozen=True)
class LeakageAssessment:
    detected_issues: tuple[LeakageFinding, ...]
    heuristic_warnings: tuple[LeakageFinding, ...]


@dataclass(frozen=True)
class QualityScore:
    score: float
    missing_cell_ratio: float
    duplicate_row_ratio: float
    constant_column_ratio: float
    high_cardinality_column_ratio: float
    penalties: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        if not 0 <= self.score <= 100:
            raise ValueError("quality score must be between 0 and 100")
        ratios = (
            self.missing_cell_ratio,
            self.duplicate_row_ratio,
            self.constant_column_ratio,
            self.high_cardinality_column_ratio,
        )
        if any(not 0 <= ratio <= 1 for ratio in ratios):
            raise ValueError("quality score ratios must be between zero and one")
        if any(penalty < 0 for _, penalty in self.penalties):
            raise ValueError("quality penalties must not be negative")


@dataclass(frozen=True)
class DatasetProfile:
    source_name: str
    file_format: Literal["csv"]
    row_count: int
    column_count: int
    size_bytes: int
    columns: tuple[ColumnProfile, ...]
    duplicate_row_count: int
    duplicate_column_groups: tuple[tuple[str, ...], ...]
    target_analysis: TargetAnalysis | None
    quality: QualityScore
    leakage: LeakageAssessment

    def __post_init__(self) -> None:
        if self.row_count < 0 or self.column_count <= 0 or self.size_bytes < 0:
            raise ValueError("dataset profile dimensions are invalid")
        if len(self.columns) != self.column_count:
            raise ValueError("profile column count does not match column schemas")
        if self.duplicate_row_count < 0 or self.duplicate_row_count > self.row_count:
            raise ValueError("duplicate row count is invalid")
        known_columns = {column.name for column in self.columns}
        grouped_columns: set[str] = set()
        for group in self.duplicate_column_groups:
            if len(group) < 2 or any(name not in known_columns for name in group):
                raise ValueError("duplicate column groups must contain known column names")
            if grouped_columns.intersection(group):
                raise ValueError("a column cannot appear in multiple duplicate groups")
            grouped_columns.update(group)
        if self.target_analysis and self.target_analysis.column_name not in {
            column.name for column in self.columns
        }:
            raise ValueError("target analysis refers to an unknown column")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation of this validated schema."""
        return asdict(self)
