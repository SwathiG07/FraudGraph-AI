"""Causal transaction features built only from strictly earlier account activity."""

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fraudgraph.ingestion.schemas import TabularDataset

_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d-%m-%Y")


class TransactionFeatureError(ValueError):
    """Raised when required transaction fields are absent or invalid."""


@dataclass(frozen=True)
class TransactionFeatureConfig:
    """Explicit source-column selection and trailing time windows (in days)."""

    account_column: str
    timestamp_column: str
    amount_column: str | None = None
    rolling_windows_days: tuple[float, ...] = (1.0, 7.0, 30.0)

    def __post_init__(self) -> None:
        if not self.account_column:
            raise ValueError("account_column must be selected explicitly")
        if not self.timestamp_column:
            raise ValueError("timestamp_column must be selected explicitly")
        selected = [self.account_column, self.timestamp_column]
        if self.amount_column:
            selected.append(self.amount_column)
        if len(set(selected)) != len(selected):
            raise ValueError("account, timestamp, and amount columns must be distinct")
        if any(not math.isfinite(window) or window <= 0 for window in self.rolling_windows_days):
            raise ValueError("rolling window lengths must be finite positive day counts")
        if len(set(self.rolling_windows_days)) != len(self.rolling_windows_days):
            raise ValueError("rolling_windows_days must not contain duplicates")


@dataclass(frozen=True)
class TransactionFeatureRecord:
    row_index: int
    values: tuple[tuple[str, float | int | None], ...]


@dataclass(frozen=True)
class TransactionFeatureMetadata:
    account_column: str
    timestamp_column: str
    amount_column: str | None
    generated_columns: tuple[str, ...]
    unavailable_features: tuple[str, ...]
    missing_account_rows: int
    missing_amount_or_invalid_rows: int
    prediction_time_assumption: str


@dataclass(frozen=True)
class TransactionFeatureResult:
    records: tuple[TransactionFeatureRecord, ...]
    metadata: TransactionFeatureMetadata


def engineer_transaction_features(
    dataset: TabularDataset,
    config: TransactionFeatureConfig,
) -> TransactionFeatureResult:
    """Create row-aligned history features without mutating the input dataset.

    All calculations use records with timestamps strictly earlier than the
    current transaction. Transactions sharing a timestamp are evaluated as a
    group, so same-time rows never leak information into one another.
    """
    required = {config.account_column, config.timestamp_column}
    if config.amount_column:
        required.add(config.amount_column)
    missing = required - set(dataset.columns)
    if missing:
        raise TransactionFeatureError(
            f"Required transaction columns are missing: {sorted(missing)}. "
            "Select existing account, timestamp, and optional amount columns explicitly."
        )

    account_index = dataset.columns.index(config.account_column)
    timestamp_index = dataset.columns.index(config.timestamp_column)
    amount_index = dataset.columns.index(config.amount_column) if config.amount_column else None
    timestamps = [_parse_timestamp(row[timestamp_index]) for row in dataset.rows]
    invalid_timestamps = sum(timestamp is None for timestamp in timestamps)
    if invalid_timestamps:
        raise TransactionFeatureError(
            f"Cannot build causal features: {config.timestamp_column!r} has "
            f"{invalid_timestamps} missing or invalid timestamp value(s)."
        )

    amounts: list[float | None] = []
    invalid_amounts = 0
    for row in dataset.rows:
        raw = row[amount_index] if amount_index is not None else None
        try:
            amount = float(raw) if raw is not None else None
        except ValueError:
            amount = None
        if amount is not None and not math.isfinite(amount):
            amount = None
        if amount is None and amount_index is not None:
            invalid_amounts += 1
        amounts.append(amount)

    generated = _feature_names(config)
    collisions = set(generated) & set(dataset.columns)
    if collisions:
        raise TransactionFeatureError(
            f"Generated feature names would overwrite source columns: {sorted(collisions)}."
        )

    output: list[dict[str, float | int | None]] = [dict.fromkeys(generated) for _ in dataset.rows]
    account_rows: dict[str, list[int]] = defaultdict(list)
    missing_account_rows = 0
    for index, row in enumerate(dataset.rows):
        account = row[account_index]
        if account is None or not account.strip():
            missing_account_rows += 1
        else:
            account_rows[account.strip()].append(index)

    windows = tuple(sorted(config.rolling_windows_days))
    for indexes in account_rows.values():
        ordered = sorted(indexes, key=lambda index: (timestamps[index], index))
        queues: dict[float, deque[tuple[datetime, float | None]]] = {
            days: deque() for days in windows
        }
        window_sums = dict.fromkeys(windows, 0.0)
        window_amount_counts = dict.fromkeys(windows, 0)
        prior_count = 0
        prior_amount_count = 0
        prior_amount_mean = 0.0
        prior_amount_m2 = 0.0
        first_timestamp: datetime | None = None
        previous_timestamp: datetime | None = None

        cursor = 0
        while cursor < len(ordered):
            current_time = timestamps[ordered[cursor]]
            group_end = cursor + 1
            while group_end < len(ordered) and timestamps[ordered[group_end]] == current_time:
                group_end += 1
            if current_time is None:
                raise AssertionError("timestamp validation should exclude missing values")

            for days in windows:
                cutoff = current_time - timedelta(days=days)
                queue = queues[days]
                while queue and queue[0][0] < cutoff:
                    _, old_amount = queue.popleft()
                    if old_amount is not None:
                        window_sums[days] -= old_amount
                        window_amount_counts[days] -= 1

            elapsed_days = (
                (current_time - first_timestamp).total_seconds() / 86_400
                if first_timestamp is not None
                else 0.0
            )
            seconds_since_previous = (
                (current_time - previous_timestamp).total_seconds()
                if previous_timestamp is not None
                else None
            )
            cumulative_mean = prior_amount_mean if prior_amount_count else None
            cumulative_std = (
                math.sqrt(prior_amount_m2 / prior_amount_count) if prior_amount_count else None
            )

            for index in ordered[cursor:group_end]:
                values: dict[str, float | int | None] = {
                    _account_feature(config, "transaction_count_before"): prior_count,
                    _account_feature(config, "transactions_per_day_before"): prior_count
                    / elapsed_days
                    if elapsed_days > 0
                    else None,
                    _account_feature(config, "seconds_since_previous"): seconds_since_previous,
                }
                if amount_index is not None:
                    values[_account_feature(config, "amount_mean_before")] = cumulative_mean
                    values[_account_feature(config, "amount_std_before")] = cumulative_std
                for days in windows:
                    queue = queues[days]
                    values[_rolling_count_name(config, days)] = len(queue)
                    if amount_index is not None:
                        amount_count = window_amount_counts[days]
                        values[_rolling_mean_name(config, days)] = (
                            window_sums[days] / amount_count if amount_count else None
                        )
                output[index] = values

            group_indices = ordered[cursor:group_end]
            if first_timestamp is None:
                first_timestamp = current_time
            for index in group_indices:
                amount = amounts[index]
                if amount is not None:
                    prior_amount_count += 1
                    delta = amount - prior_amount_mean
                    prior_amount_mean += delta / prior_amount_count
                    prior_amount_m2 += delta * (amount - prior_amount_mean)
                for days in windows:
                    queues[days].append((current_time, amount))
                    if amount is not None:
                        window_sums[days] += amount
                        window_amount_counts[days] += 1
            prior_count += len(group_indices)
            previous_timestamp = current_time
            cursor = group_end

    unavailable: list[str] = []
    if amount_index is None:
        unavailable.append(
            "Cumulative and rolling amount statistics were not generated because no "
            "amount column was selected."
        )
    elif invalid_amounts == dataset.row_count:
        unavailable.append(
            f"Amount statistics could not be generated because {config.amount_column!r} "
            "has no finite numeric values."
        )
    elif invalid_amounts:
        unavailable.append(
            f"{invalid_amounts} row(s) have missing or non-numeric amounts; those "
            "rows are excluded "
            "from amount means and deviations."
        )
    if missing_account_rows:
        unavailable.append(
            f"{missing_account_rows} row(s) have no account identifier; prior-account "
            "features are null for them."
        )

    return TransactionFeatureResult(
        records=tuple(
            TransactionFeatureRecord(index, tuple(output[index].items()))
            for index in range(dataset.row_count)
        ),
        metadata=TransactionFeatureMetadata(
            account_column=config.account_column,
            timestamp_column=config.timestamp_column,
            amount_column=config.amount_column,
            generated_columns=generated,
            unavailable_features=tuple(unavailable),
            missing_account_rows=missing_account_rows,
            missing_amount_or_invalid_rows=invalid_amounts,
            prediction_time_assumption=(
                "Account ID, transaction timestamp, and amount (when selected) are available "
                "at prediction time. Features use only transactions with strictly earlier "
                "timestamps; same-time transactions do not contribute to one another. "
                "Naive timestamps are interpreted as UTC."
            ),
        ),
    )


def _feature_names(config: TransactionFeatureConfig) -> tuple[str, ...]:
    names = [
        _account_feature(config, "transaction_count_before"),
        _account_feature(config, "transactions_per_day_before"),
        _account_feature(config, "seconds_since_previous"),
    ]
    if config.amount_column:
        names.extend(
            [
                _account_feature(config, "amount_mean_before"),
                _account_feature(config, "amount_std_before"),
            ]
        )
    for days in config.rolling_windows_days:
        names.append(_rolling_count_name(config, days))
        if config.amount_column:
            names.append(_rolling_mean_name(config, days))
    return tuple(names)


def _account_feature(config: TransactionFeatureConfig, suffix: str) -> str:
    return f"{config.account_column}_{suffix}"


def _window_label(days: float) -> str:
    return f"{days:g}d"


def _rolling_count_name(config: TransactionFeatureConfig, days: float) -> str:
    return _account_feature(config, f"rolling_{_window_label(days)}_count_before")


def _rolling_mean_name(config: TransactionFeatureConfig, days: float) -> str:
    return _account_feature(config, f"rolling_{_window_label(days)}_amount_mean_before")


def _parse_timestamp(value: str | None) -> datetime | None:
    if value is None or not value.strip():
        return None
    candidate = value.strip()
    try:
        parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
        for date_format in _DATE_FORMATS:
            try:
                parsed = datetime.strptime(candidate, date_format)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_transaction_timestamp(value: str | None) -> datetime | None:
    """Parse a transaction timestamp using the existing feature-engineering rules."""
    return _parse_timestamp(value)
