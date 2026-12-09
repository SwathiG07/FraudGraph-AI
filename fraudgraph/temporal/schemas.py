"""Validated, JSON-compatible schemas for temporal intelligence."""

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TemporalFeatureRecord:
    row_index: int
    values: tuple[tuple[str, float | int | None], ...]

    def __post_init__(self) -> None:
        if self.row_index < 0 or len({name for name, _ in self.values}) != len(self.values):
            raise ValueError("temporal feature records require valid indexes and unique names")
        if any(
            value is not None
            and (type(value) not in {int, float} or not math.isfinite(float(value)))
            for _, value in self.values
        ):
            raise ValueError("temporal features must contain finite numeric or null values")


@dataclass(frozen=True)
class TemporalFeatureMetadata:
    source_name: str
    row_count: int
    timestamp_column: str
    account_column: str | None
    generated_columns: tuple[str, ...]
    unavailable_features: tuple[str, ...]
    missing_identifier_rows: int
    partition_isolation: bool
    predictive_safe: bool
    partition_row_counts: tuple[tuple[str, int], ...]
    prediction_time_assumption: str
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.source_name or not self.timestamp_column or self.row_count < 0:
            raise ValueError("temporal metadata requires source, timestamp, and valid row count")
        if len(set(self.generated_columns)) != len(self.generated_columns):
            raise ValueError("temporal generated feature names must be unique")
        if self.missing_identifier_rows < 0 or self.missing_identifier_rows > self.row_count:
            raise ValueError("temporal missing identifier count is invalid")
        if self.predictive_safe != self.partition_isolation:
            raise ValueError("predictive safety must match temporal partition isolation")
        if (
            self.partition_row_counts
            and sum(count for _, count in self.partition_row_counts) != self.row_count
        ):
            raise ValueError("temporal partition row counts must sum to the dataset row count")


@dataclass(frozen=True)
class TemporalFeatureResult:
    records: tuple[TemporalFeatureRecord, ...]
    metadata: TemporalFeatureMetadata

    def __post_init__(self) -> None:
        if len(self.records) != self.metadata.row_count:
            raise ValueError("temporal feature records must match metadata row count")
        if tuple(record.row_index for record in self.records) != tuple(
            range(self.metadata.row_count)
        ):
            raise ValueError("temporal feature records must be in original row order")
        if any(
            tuple(name for name, _ in record.values) != self.metadata.generated_columns
            for record in self.records
        ):
            raise ValueError("temporal feature rows must use the declared feature schema")

    def to_dict(self) -> dict[str, object]:
        return {"metadata": asdict(self.metadata), "records": [asdict(row) for row in self.records]}


@dataclass(frozen=True)
class AnomalyRecord:
    row_index: int
    partition: str
    score: float
    is_anomaly: bool
    evidence: tuple[str, ...] = ()
    entity_id: str | None = None

    def __post_init__(self) -> None:
        if self.row_index < 0 or self.partition not in {
            "training",
            "validation",
            "test",
            "inference",
        }:
            raise ValueError("anomaly record row or partition is invalid")
        if not math.isfinite(self.score):
            raise ValueError("anomaly score must be finite")


@dataclass(frozen=True)
class AnomalyReport:
    algorithm: str
    feature_columns: tuple[str, ...]
    training_row_count: int
    scored_partition: str
    scored_row_count: int
    anomaly_count: int
    anomaly_proportion: float
    score_minimum: float
    score_median: float
    score_maximum: float
    top_records: tuple[AnomalyRecord, ...]
    configuration: dict[str, Any]
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.algorithm or not self.feature_columns or self.training_row_count < 2:
            raise ValueError("anomaly reports require an algorithm, features, and training rows")
        if self.scored_partition not in {"training", "validation", "test", "inference"}:
            raise ValueError("anomaly report scored partition is invalid")
        if self.scored_row_count <= 0 or not 0 <= self.anomaly_count <= self.scored_row_count:
            raise ValueError("anomaly report counts are invalid")
        if not math.isclose(self.anomaly_proportion, self.anomaly_count / self.scored_row_count):
            raise ValueError("anomaly proportion does not match the report counts")
        if any(
            not math.isfinite(value)
            for value in (self.score_minimum, self.score_median, self.score_maximum)
        ):
            raise ValueError("anomaly score summary must be finite")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
