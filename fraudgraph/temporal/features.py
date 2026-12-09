"""Leakage-safe account and transaction history features."""

import math
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta

from fraudgraph.features import parse_transaction_timestamp
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.schemas import DataSplit
from fraudgraph.temporal.config import TemporalFeatureConfig
from fraudgraph.temporal.errors import TemporalError
from fraudgraph.temporal.schemas import (
    TemporalFeatureMetadata,
    TemporalFeatureRecord,
    TemporalFeatureResult,
)


def engineer_temporal_features(
    dataset: TabularDataset,
    config: TemporalFeatureConfig,
    split: DataSplit | None = None,
) -> TemporalFeatureResult:
    """Build strictly historical features, preserving row order and source data.

    A supplied split isolates histories by partition so records in validation or
    test cannot change training features. Without a split, all rows are treated
    as an exploratory as-of-time history and metadata marks the output unsafe
    for predictive fitting.
    """
    required = {
        name
        for name in (
            config.timestamp_column,
            config.account_column,
            config.amount_column,
            config.merchant_column,
            config.device_column,
        )
        if name is not None
    }
    missing = required - set(dataset.columns)
    if missing:
        raise TemporalError(f"Configured temporal columns are missing: {sorted(missing)}.")
    if split is not None and split.row_count != dataset.row_count:
        raise TemporalError("DataSplit row_count must match the source dataset exactly.")
    if split is not None and split.target_column in required:
        raise TemporalError("The target column cannot be used as a temporal feature source.")

    indexes = {column: dataset.columns.index(column) for column in required}
    times = [
        parse_transaction_timestamp(row[indexes[config.timestamp_column]]) for row in dataset.rows
    ]
    invalid_count = sum(value is None for value in times)
    if invalid_count:
        raise TemporalError(
            f"Timestamp column {config.timestamp_column!r} has {invalid_count} missing or "
            "invalid values."
        )
    if split is not None and split.strategy == "chronological":
        _validate_chronological_boundaries(times, split)

    partition_ranks = _partition_ranks(split) if split else (0,) * dataset.row_count
    windows = tuple(sorted(config.rolling_windows_hours))
    feature_names = _feature_names(config, windows)
    output: list[dict[str, float | int | None]] = [
        dict.fromkeys(feature_names) for _ in dataset.rows
    ]

    groups: dict[tuple[int, str | None], list[int]] = defaultdict(list)
    missing_ids = 0
    for row_index, row in enumerate(dataset.rows):
        raw_account = row[indexes[config.account_column]] if config.account_column else "__all__"
        account = raw_account.strip() if raw_account is not None else None
        if account == "" or account is None:
            missing_ids += 1
            continue
        groups[(partition_ranks[row_index], account)].append(row_index)

    for (_, _account), rows in groups.items():
        rows.sort(key=lambda row_index: (times[row_index], row_index))
        row_times = [times[row_index] for row_index in rows]
        row_amounts = [
            _number(dataset.rows[row_index], indexes.get(config.amount_column))
            for row_index in rows
        ]
        amount_sums = [0.0]
        amount_squares = [0.0]
        valid_amounts = [0]
        for amount in row_amounts:
            amount_sums.append(amount_sums[-1] + (amount if amount is not None else 0.0))
            amount_squares.append(
                amount_squares[-1] + (amount * amount if amount is not None else 0.0)
            )
            valid_amounts.append(valid_amounts[-1] + int(amount is not None))
        maxima: dict[float, deque[tuple[int, float]]] = {window: deque() for window in windows}
        cumulative_count = 0
        amount_count = 0
        amount_mean = 0.0
        amount_m2 = 0.0
        first_time: datetime | None = None
        previous_time: datetime | None = None
        hours: Counter[int] = Counter()
        merchant_counts: Counter[str] = Counter()
        device_counts: Counter[str] = Counter()
        merchant_streak = 0
        device_streak = 0
        last_merchant: str | None = None
        last_device: str | None = None
        cursor = 0
        while cursor < len(rows):
            event_time = row_times[cursor]
            if event_time is None:
                raise AssertionError("validated timestamps cannot be missing")
            group_end = cursor + 1
            while group_end < len(rows) and row_times[group_end] == event_time:
                group_end += 1
            equal_rows = rows[cursor:group_end]
            duration_days = (event_time - first_time).total_seconds() / 86400 if first_time else 0.0
            seconds_since = (event_time - previous_time).total_seconds() if previous_time else None
            windows_summary: dict[
                float, tuple[int, float, float | None, float | None, float | None]
            ] = {}
            frequency_changes: dict[float, int] = {}
            spending_changes: dict[float, float | None] = {}
            for window in windows:
                duration = timedelta(hours=window)
                recent_start = event_time - duration
                previous_start = event_time - duration * 2
                recent_start_index = bisect_left(row_times, recent_start, 0, cursor)
                previous_start_index = bisect_left(row_times, previous_start, 0, recent_start_index)
                count = cursor - recent_start_index
                amount_count_window = valid_amounts[cursor] - valid_amounts[recent_start_index]
                amount_sum = amount_sums[cursor] - amount_sums[recent_start_index]
                amount_square_sum = amount_squares[cursor] - amount_squares[recent_start_index]
                mean = amount_sum / amount_count_window if amount_count_window else None
                variance = (
                    max(0.0, amount_square_sum / amount_count_window - mean * mean)
                    if amount_count_window and mean is not None
                    else None
                )
                max_queue = maxima[window]
                while max_queue and row_times[max_queue[0][0]] < recent_start:
                    max_queue.popleft()
                maximum = max_queue[0][1] if max_queue else None
                prior_count_window = recent_start_index - previous_start_index
                prior_amount_count = (
                    valid_amounts[recent_start_index] - valid_amounts[previous_start_index]
                )
                prior_amount_sum = (
                    amount_sums[recent_start_index] - amount_sums[previous_start_index]
                )
                prior_mean = prior_amount_sum / prior_amount_count if prior_amount_count else None
                windows_summary[window] = (
                    count,
                    amount_sum,
                    mean,
                    math.sqrt(variance) if variance is not None else None,
                    maximum,
                )
                frequency_changes[window] = count - prior_count_window
                spending_changes[window] = (
                    mean - prior_mean if mean is not None and prior_mean is not None else None
                )

            for row_index in equal_rows:
                row = dataset.rows[row_index]
                amount = _number(row, indexes.get(config.amount_column))
                merchant = _clean(row, indexes.get(config.merchant_column))
                device = _clean(row, indexes.get(config.device_column))
                prior_std = math.sqrt(amount_m2 / amount_count) if amount_count else None
                values: dict[str, float | int | None] = {
                    "temporal_prior_transaction_count": cumulative_count,
                    "temporal_transactions_per_day": cumulative_count / duration_days
                    if duration_days > 0
                    else None,
                    "temporal_seconds_since_previous": seconds_since,
                    "temporal_prior_amount_mean": amount_mean if amount_count else None,
                    "temporal_prior_amount_std": prior_std,
                    "temporal_amount_deviation_z": (amount - amount_mean) / prior_std
                    if amount is not None
                    and amount_count >= config.minimum_history
                    and prior_std is not None
                    and prior_std > 0
                    else None,
                    "temporal_unusual_hour": int(
                        cumulative_count >= config.minimum_history
                        and hours[event_time.hour] / cumulative_count < config.unusual_hour_fraction
                    ),
                    "temporal_prior_typical_hour": min(hours, key=lambda hour: (-hours[hour], hour))
                    if hours
                    else None,
                    "temporal_prior_merchant_diversity": len(merchant_counts),
                    "temporal_prior_device_diversity": len(device_counts),
                    "temporal_prior_merchant_count": merchant_counts[merchant]
                    if merchant is not None
                    else None,
                    "temporal_prior_device_count": device_counts[device]
                    if device is not None
                    else None,
                    "temporal_consecutive_merchant_count": merchant_streak
                    if merchant is not None and merchant == last_merchant
                    else 0
                    if merchant is not None
                    else None,
                    "temporal_consecutive_device_count": device_streak
                    if device is not None and device == last_device
                    else 0
                    if device is not None
                    else None,
                }
                for window in windows:
                    label = _window_label(window)
                    count, amount_sum, mean, std, maximum = windows_summary[window]
                    values[f"temporal_{label}_count"] = count
                    values[f"temporal_{label}_amount_sum"] = amount_sum
                    values[f"temporal_{label}_amount_mean"] = mean
                    values[f"temporal_{label}_amount_std"] = std
                    values[f"temporal_{label}_amount_max"] = maximum
                    values[f"temporal_{label}_frequency_change"] = frequency_changes[window]
                    values[f"temporal_{label}_spending_change"] = spending_changes[window]
                output[row_index] = {name: values.get(name) for name in feature_names}

            if first_time is None:
                first_time = event_time
            for position, row_index in enumerate(equal_rows, start=cursor):
                row = dataset.rows[row_index]
                amount = row_amounts[position]
                merchant = _clean(row, indexes.get(config.merchant_column))
                device = _clean(row, indexes.get(config.device_column))
                for window in windows:
                    queue = maxima[window]
                    if amount is not None:
                        while queue and queue[-1][1] <= amount:
                            queue.pop()
                        queue.append((position, amount))
                hours[event_time.hour] += 1
                if merchant is not None:
                    merchant_counts[merchant] += 1
                if device is not None:
                    device_counts[device] += 1
                if amount is not None:
                    amount_count += 1
                    delta = amount - amount_mean
                    amount_mean += delta / amount_count
                    amount_m2 += delta * (amount - amount_mean)
            merchant_batch = {
                _clean(dataset.rows[index], indexes.get(config.merchant_column))
                for index in equal_rows
            }
            if len(merchant_batch) == 1 and None not in merchant_batch:
                batch_merchant = next(iter(merchant_batch))
                merchant_streak = (
                    merchant_streak + len(equal_rows)
                    if batch_merchant == last_merchant
                    else len(equal_rows)
                )
                last_merchant = batch_merchant
            else:
                merchant_streak = 0
                last_merchant = None
            device_batch = {
                _clean(dataset.rows[index], indexes.get(config.device_column))
                for index in equal_rows
            }
            if len(device_batch) == 1 and None not in device_batch:
                batch_device = next(iter(device_batch))
                device_streak = (
                    device_streak + len(equal_rows)
                    if batch_device == last_device
                    else len(equal_rows)
                )
                last_device = batch_device
            else:
                device_streak = 0
                last_device = None
            cumulative_count += len(equal_rows)
            previous_time = event_time
            cursor = group_end

    unavailable = []
    if config.amount_column is None:
        unavailable.append(
            "Amount-based statistics unavailable because no amount column was configured."
        )
    if config.merchant_column is None:
        unavailable.append(
            "Merchant usage features unavailable because no merchant column was configured."
        )
    if config.device_column is None:
        unavailable.append(
            "Device usage features unavailable because no device column was configured."
        )
    if missing_ids:
        unavailable.append(
            f"{missing_ids} rows have missing account IDs; account history features are null."
        )
    predictive_safe = split is not None
    return TemporalFeatureResult(
        records=tuple(
            TemporalFeatureRecord(i, tuple(output[i].items())) for i in range(dataset.row_count)
        ),
        metadata=TemporalFeatureMetadata(
            source_name=dataset.source_name,
            row_count=dataset.row_count,
            timestamp_column=config.timestamp_column,
            account_column=config.account_column,
            generated_columns=feature_names,
            unavailable_features=tuple(unavailable),
            missing_identifier_rows=missing_ids,
            partition_isolation=predictive_safe,
            predictive_safe=predictive_safe,
            partition_row_counts=(
                tuple(
                    (name, len(indices))
                    for name, indices in zip(
                        ("training", "validation", "test"),
                        (split.train_indices, split.validation_indices, split.test_indices),
                        strict=True,
                    )
                )
                if split
                else ()
            ),
            prediction_time_assumption=(
                "Only prior strictly earlier transactions in the same account and split partition "
                "contribute. Equal-time rows are scored from the same pre-event history. Naive "
                "timestamps are interpreted as UTC; configured identifiers and values must be "
                "available at the prediction decision time."
            ),
            warnings=()
            if predictive_safe
            else (
                "Exploratory as-of-time output has no train/validation/test partition isolation; "
                "do not use it for predictive model fitting.",
            ),
        ),
    )


def _feature_names(config: TemporalFeatureConfig, windows: tuple[float, ...]) -> tuple[str, ...]:
    names = [
        "temporal_prior_transaction_count",
        "temporal_transactions_per_day",
        "temporal_seconds_since_previous",
        "temporal_unusual_hour",
        "temporal_prior_typical_hour",
    ]
    if config.amount_column:
        names.extend(
            (
                "temporal_prior_amount_mean",
                "temporal_prior_amount_std",
                "temporal_amount_deviation_z",
            )
        )
    if config.merchant_column:
        names.extend(
            (
                "temporal_prior_merchant_diversity",
                "temporal_prior_merchant_count",
                "temporal_consecutive_merchant_count",
            )
        )
    if config.device_column:
        names.extend(
            (
                "temporal_prior_device_diversity",
                "temporal_prior_device_count",
                "temporal_consecutive_device_count",
            )
        )
    for window in windows:
        label = _window_label(window)
        names.extend((f"temporal_{label}_count", f"temporal_{label}_frequency_change"))
        if config.amount_column:
            names.extend(
                (
                    f"temporal_{label}_amount_sum",
                    f"temporal_{label}_amount_mean",
                    f"temporal_{label}_amount_std",
                    f"temporal_{label}_amount_max",
                    f"temporal_{label}_spending_change",
                )
            )
    return tuple(names)


def _partition_ranks(split: DataSplit | None) -> tuple[int, ...]:
    if split is None:
        return ()
    ranks = [-1] * split.row_count
    for rank, partition in enumerate(
        (split.train_indices, split.validation_indices, split.test_indices)
    ):
        for index in partition:
            ranks[index] = rank
    if any(value < 0 for value in ranks):
        raise TemporalError("DataSplit must assign every row to exactly one partition.")
    return tuple(ranks)


def _validate_chronological_boundaries(times: list[datetime | None], split: DataSplit) -> None:
    groups = (split.train_indices, split.validation_indices, split.test_indices)
    previous_max = None
    for label, indices in zip(("training", "validation", "test"), groups, strict=True):
        current = [times[index] for index in indices]
        if any(value is None for value in current):
            raise TemporalError("Chronological split includes an invalid timestamp.")
        if previous_max is not None and min(current) <= previous_max:
            raise TemporalError(
                f"Chronological split {label} timestamps must be strictly after the "
                "previous partition."
            )
        previous_max = max(current)


def _number(row: tuple[str | None, ...], index: int | None) -> float | None:
    if index is None or row[index] is None:
        return None
    try:
        number = float(row[index])
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean(row: tuple[str | None, ...], index: int | None) -> str | None:
    if index is None or row[index] is None or not row[index].strip():
        return None
    return row[index].strip()


def _window_label(hours: float) -> str:
    return f"{hours:g}h"
