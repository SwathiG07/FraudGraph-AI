"""Deterministic profiling and dataset-quality analysis."""

import hashlib
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone

from fraudgraph.ingestion.schemas import (
    CategoricalSummary,
    ColumnProfile,
    DatasetProfile,
    HistogramBin,
    LeakageAssessment,
    LeakageFinding,
    NumericSummary,
    QualityScore,
    TabularDataset,
    TargetAnalysis,
    ValueFrequency,
)

_TARGET_NAME_TOKENS = {"fraud", "target", "label", "class", "outcome", "default", "chargeback"}
_LEAKAGE_NAME_TOKENS = {
    "after",
    "post",
    "final",
    "result",
    "outcome",
    "settled",
    "chargeback",
    "reversal",
    "resolution",
    "dispute",
}
_IDENTIFIER_NAME_TOKENS = {
    "id",
    "uuid",
    "account",
    "acct",
    "customer",
    "card",
    "email",
    "phone",
    "device",
    "sender",
    "receiver",
    "beneficiary",
    "merchant",
    "token",
}
_DATETIME_NAME_TOKENS = {"date", "datetime", "time", "timestamp", "created", "updated"}
_DATETIME_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M",
)


@dataclass(frozen=True)
class ProfilingConfig:
    """Documented thresholds used for heuristic column suggestions."""

    high_cardinality_min_unique: int = 20
    high_cardinality_min_ratio: float = 0.5
    max_class_count: int = 20
    imbalance_ratio_threshold: float = 3.0
    histogram_bins: int = 10
    top_categories: int = 10

    def __post_init__(self) -> None:
        if (
            type(self.high_cardinality_min_unique) is not int
            or self.high_cardinality_min_unique < 2
        ):
            raise ValueError("high_cardinality_min_unique must be at least two")
        if not 0 < self.high_cardinality_min_ratio <= 1:
            raise ValueError("high_cardinality_min_ratio must be in (0, 1]")
        if any(
            type(value) is not int or value < minimum
            for value, minimum in (
                (self.max_class_count, 2),
                (self.histogram_bins, 1),
                (self.top_categories, 1),
            )
        ):
            raise ValueError("class, histogram, and category limits must be positive")
        if not math.isfinite(self.imbalance_ratio_threshold) or self.imbalance_ratio_threshold < 1:
            raise ValueError("imbalance_ratio_threshold must be at least one")


def profile_dataset(
    dataset: TabularDataset,
    target_column: str | None = None,
    config: ProfilingConfig | None = None,
) -> DatasetProfile:
    """Profile a loaded dataset and optionally analyse a user-selected target."""
    settings = config or ProfilingConfig()
    if target_column is not None and target_column not in dataset.columns:
        raise ValueError(f"Target column {target_column!r} does not exist in the dataset.")

    columns = tuple(
        _profile_column(dataset, index, name, settings)
        for index, name in enumerate(dataset.columns)
    )
    duplicate_rows = _count_duplicate_rows(dataset)
    duplicate_groups = _find_duplicate_column_groups(dataset)
    target_analysis = (
        _analyse_target(dataset, target_column, settings) if target_column is not None else None
    )
    leakage = _assess_leakage(dataset, target_column)
    quality = _quality_score(dataset, columns, duplicate_rows)
    return DatasetProfile(
        source_name=dataset.source_name,
        file_format=dataset.file_format,
        row_count=dataset.row_count,
        column_count=dataset.column_count,
        size_bytes=dataset.size_bytes,
        columns=columns,
        duplicate_row_count=duplicate_rows,
        duplicate_column_groups=duplicate_groups,
        target_analysis=target_analysis,
        quality=quality,
        leakage=leakage,
    )


def _profile_column(
    dataset: TabularDataset, index: int, name: str, config: ProfilingConfig
) -> ColumnProfile:
    values = [row[index] for row in dataset.rows]
    present = [value.strip() for value in values if value is not None and value.strip()]
    missing_count = len(values) - len(present)
    distinct_count = len(set(present))
    count = len(values)
    ratio = distinct_count / len(present) if present else 0.0
    inferred_type = _infer_type(name, present)
    high_cardinality = (
        distinct_count >= config.high_cardinality_min_unique
        and ratio >= config.high_cardinality_min_ratio
    )
    name_tokens = _tokens(name)
    identifier_suggested = bool(name_tokens & _IDENTIFIER_NAME_TOKENS) or (
        len(present) >= config.high_cardinality_min_unique and ratio >= 0.98
    )
    suggestion_reasons: list[str] = []
    if identifier_suggested:
        suggestion_reasons.append(
            "Column name resembles an entity identifier or nearly every non-missing "
            "value is unique."
        )
    target_suggested = bool(name_tokens & _TARGET_NAME_TOKENS) or (
        not identifier_suggested
        and inferred_type in {"categorical", "numerical"}
        and 2 <= distinct_count <= config.max_class_count
    )
    if target_suggested:
        suggestion_reasons.append(
            "Column name resembles a label or its observed cardinality is compatible with a target."
        )
    if inferred_type == "datetime":
        suggestion_reasons.append("Values parse consistently as dates or timestamps.")

    numeric_summary = None
    categorical_summary = None
    datetime_values: list[datetime] = []
    if inferred_type == "numerical" and present:
        numeric_summary = _numeric_summary(present, config.histogram_bins)
    elif inferred_type == "categorical" and present:
        categorical_summary = _categorical_summary(present, config.top_categories)
    elif inferred_type == "datetime":
        datetime_values = [parsed for value in present if (parsed := _parse_datetime(value))]

    return ColumnProfile(
        name=name,
        inferred_type=inferred_type,
        count=count,
        missing_count=missing_count,
        missing_percentage=(missing_count / count * 100) if count else 0.0,
        distinct_count=distinct_count,
        distinct_ratio=ratio,
        constant=bool(present) and distinct_count <= 1,
        high_cardinality=high_cardinality,
        identifier_suggested=identifier_suggested,
        target_suggested=target_suggested,
        suggestion_reasons=tuple(suggestion_reasons),
        numeric=numeric_summary,
        categorical=categorical_summary,
        datetime_minimum=min(datetime_values).isoformat() if datetime_values else None,
        datetime_maximum=max(datetime_values).isoformat() if datetime_values else None,
    )


def _infer_type(name: str, values: list[str]) -> str:
    if not values:
        return "unknown"
    parsed_dates = [_parse_datetime(value) for value in values]
    date_ratio = sum(value is not None for value in parsed_dates) / len(values)
    name_suggests_date = bool(_tokens(name) & _DATETIME_NAME_TOKENS)
    values_look_temporal = any(
        any(mark in value for mark in ("-", "/", ":", "T", "Z")) for value in values
    )
    if date_ratio >= 0.9 and (name_suggests_date or values_look_temporal):
        return "datetime"
    if all(_parse_number(value) is not None for value in values):
        return "numerical"
    return "categorical"


def _parse_number(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _parse_datetime(value: str) -> datetime | None:
    candidate = value.strip()
    try:
        parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    except ValueError:
        pass
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.combine(datetime.strptime(candidate, fmt).date(), datetime.min.time())
        except ValueError:
            continue
    try:
        parsed_date = date.fromisoformat(candidate)
        return datetime.combine(parsed_date, datetime.min.time())
    except ValueError:
        return None


def _numeric_summary(values: list[str], bins: int) -> NumericSummary:
    numeric_values = sorted(float(value) for value in values)
    count = len(numeric_values)
    minimum, maximum = numeric_values[0], numeric_values[-1]
    first_quartile = _quantile(numeric_values, 0.25)
    median = _quantile(numeric_values, 0.5)
    third_quartile = _quantile(numeric_values, 0.75)
    spread = third_quartile - first_quartile
    outlier_low = first_quartile - 1.5 * spread
    outlier_high = third_quartile + 1.5 * spread
    outlier_count = sum(value < outlier_low or value > outlier_high for value in numeric_values)
    return NumericSummary(
        count=count,
        minimum=minimum,
        maximum=maximum,
        mean=statistics.fmean(numeric_values),
        median=median,
        standard_deviation=statistics.pstdev(numeric_values),
        first_quartile=first_quartile,
        third_quartile=third_quartile,
        outlier_count=outlier_count,
        histogram=_histogram(numeric_values, bins),
    )


def _quantile(values: list[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    low_value, high_value = values[lower], values[upper]
    if low_value < 0 < high_value:
        return low_value * (1 - weight) + high_value * weight
    return low_value + (high_value - low_value) * weight


def _histogram(values: list[float], bins: int) -> tuple[HistogramBin, ...]:
    minimum, maximum = values[0], values[-1]
    if minimum == maximum:
        return (HistogramBin(minimum, maximum, len(values)),)
    scale = max(abs(minimum), abs(maximum))
    scaled_minimum = minimum / scale
    scaled_maximum = maximum / scale
    width = (scaled_maximum - scaled_minimum) / bins
    counts = [0] * bins
    for value in values:
        index = min(int(((value / scale) - scaled_minimum) / width), bins - 1)
        counts[index] += 1
    return tuple(
        HistogramBin(
            lower=max(minimum, (scaled_minimum + index * width) * scale),
            upper=(
                maximum
                if index == bins - 1
                else min(maximum, (scaled_minimum + (index + 1) * width) * scale)
            ),
            count=count,
        )
        for index, count in enumerate(counts)
    )


def _categorical_summary(values: list[str], top_count: int) -> CategoricalSummary:
    counts = Counter(value.strip() for value in values)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    count = len(values)
    return CategoricalSummary(
        count=count,
        distinct_count=len(counts),
        top_values=tuple(
            ValueFrequency(value=value, count=amount, proportion=amount / count)
            for value, amount in ordered[:top_count]
        ),
    )


def _count_duplicate_rows(dataset: TabularDataset) -> int:
    seen: set[tuple[str | None, ...]] = set()
    duplicates = 0
    for row in dataset.rows:
        normalised = tuple(value.strip() if value is not None else None for value in row)
        if normalised in seen:
            duplicates += 1
        else:
            seen.add(normalised)
    return duplicates


def _find_duplicate_column_groups(dataset: TabularDataset) -> tuple[tuple[str, ...], ...]:
    if not dataset.row_count:
        return ()
    candidates: dict[bytes, list[int]] = {}
    for index in range(dataset.column_count):
        digest = hashlib.sha256()
        for row in dataset.rows:
            value = row[index]
            if value is None:
                digest.update(bytes((255,)))
                continue
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        candidates.setdefault(digest.digest(), []).append(index)

    groups: list[tuple[str, ...]] = []
    for indexes in candidates.values():
        if len(indexes) < 2:
            continue
        representatives: list[list[int]] = []
        for index in indexes:
            for group in representatives:
                first = group[0]
                if all(row[first] == row[index] for row in dataset.rows):
                    group.append(index)
                    break
            else:
                representatives.append([index])
        groups.extend(
            tuple(dataset.columns[index] for index in group)
            for group in representatives
            if len(group) > 1
        )
    return tuple(groups)


def _analyse_target(
    dataset: TabularDataset, target_column: str, config: ProfilingConfig
) -> TargetAnalysis:
    target_index = dataset.columns.index(target_column)
    target_profile = _profile_column(dataset, target_index, target_column, config)
    values = [row[target_index].strip() for row in dataset.rows if row[target_index] is not None]
    class_counts: tuple[ValueFrequency, ...] = ()
    imbalance_ratio: float | None = None
    imbalance_detected: bool | None = None
    if len(set(values)) >= 2 and len(set(values)) <= config.max_class_count:
        task_type = "classification"
        counts = Counter(values)
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        count = len(values)
        class_counts = tuple(
            ValueFrequency(value=value, count=amount, proportion=amount / count)
            for value, amount in ordered
        )
        imbalance_ratio = max(counts.values()) / min(counts.values())
        imbalance_detected = imbalance_ratio >= config.imbalance_ratio_threshold
        note = (
            f"Class imbalance is flagged at a majority-to-minority ratio of "
            f"{config.imbalance_ratio_threshold:g}:1 or greater."
        )
    elif target_profile.inferred_type == "numerical" and values:
        task_type = "regression"
        note = "Numeric target has more distinct values than the configured classification limit."
    else:
        task_type = "unknown"
        note = (
            "Insufficient non-missing values or too many classes for a confident task suggestion."
        )
    return TargetAnalysis(
        column_name=target_column,
        task_type=task_type,
        class_counts=class_counts,
        imbalance_ratio=imbalance_ratio,
        imbalance_detected=imbalance_detected,
        note=note,
    )


def _assess_leakage(dataset: TabularDataset, target_column: str | None) -> LeakageAssessment:
    if target_column is None:
        return LeakageAssessment(detected_issues=(), heuristic_warnings=())
    target_index = dataset.columns.index(target_column)
    target_values = tuple(row[target_index] for row in dataset.rows)
    detected: list[LeakageFinding] = []
    heuristic: list[LeakageFinding] = []
    if dataset.row_count:
        for index, column_name in enumerate(dataset.columns):
            if index == target_index:
                continue
            column_values = tuple(row[index] for row in dataset.rows)
            if column_values == target_values:
                detected.append(
                    LeakageFinding(
                        column_name=column_name,
                        explanation="This feature exactly duplicates the selected target values.",
                        evidence=f"All {dataset.row_count} row values match the selected target.",
                    )
                )
            if _tokens(column_name) & _LEAKAGE_NAME_TOKENS:
                heuristic.append(
                    LeakageFinding(
                        column_name=column_name,
                        explanation=(
                            "The column name may indicate information recorded after "
                            "the prediction point."
                        ),
                        evidence=(
                            "Name-based heuristic only; temporal availability was not verified."
                        ),
                    )
                )
    return LeakageAssessment(tuple(detected), tuple(heuristic))


def _quality_score(
    dataset: TabularDataset, columns: tuple[ColumnProfile, ...], duplicate_rows: int
) -> QualityScore:
    total_cells = dataset.row_count * dataset.column_count
    missing_cells = sum(column.missing_count for column in columns)
    missing_ratio = missing_cells / total_cells if total_cells else 0.0
    duplicate_ratio = duplicate_rows / dataset.row_count if dataset.row_count else 0.0
    constant_ratio = sum(column.constant for column in columns) / dataset.column_count
    high_cardinality_ratio = (
        sum(column.high_cardinality for column in columns) / dataset.column_count
    )
    if dataset.row_count == 0:
        penalties = (("no_data_rows", 100.0),)
    else:
        penalties = (
            ("missing_values", min(40.0, missing_ratio * 40.0)),
            ("duplicate_rows", min(20.0, duplicate_ratio * 20.0)),
            ("constant_columns", min(20.0, constant_ratio * 20.0)),
            ("high_cardinality_columns", min(20.0, high_cardinality_ratio * 20.0)),
        )
    score = max(0.0, round(100.0 - sum(value for _, value in penalties), 2))
    return QualityScore(
        score=score,
        missing_cell_ratio=missing_ratio,
        duplicate_row_ratio=duplicate_ratio,
        constant_column_ratio=constant_ratio,
        high_cardinality_column_ratio=high_cardinality_ratio,
        penalties=penalties,
    )


def _tokens(name: str) -> set[str]:
    return {token for token in re.split(r"[^a-z0-9]+", name.casefold()) if token}
