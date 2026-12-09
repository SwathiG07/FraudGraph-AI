"""Tests for causal transaction feature engineering."""

import pytest

from fraudgraph.features import (
    TransactionFeatureConfig,
    TransactionFeatureError,
    engineer_transaction_features,
)
from fraudgraph.ingestion.schemas import TabularDataset


def make_dataset(columns: tuple[str, ...], rows: list[tuple[str | None, ...]]) -> TabularDataset:
    return TabularDataset("generated.csv", columns, tuple(rows), 0, "csv")


def feature_map(result: object, row_index: int) -> dict[str, float | int | None]:
    record = result.records[row_index]
    return dict(record.values)


def test_history_features_use_only_strictly_earlier_transactions() -> None:
    dataset = make_dataset(
        ("account", "timestamp", "amount"),
        [
            ("A", "2026-01-01T00:00:00Z", "10"),
            ("A", "2026-01-02T00:00:00Z", "20"),
            ("A", "2026-01-02T00:00:00Z", "99"),
            ("A", "2026-01-03T00:00:00Z", "40"),
            ("B", "2026-01-02T00:00:00Z", "5"),
        ],
    )
    original_rows = dataset.rows
    config = TransactionFeatureConfig(
        account_column="account",
        timestamp_column="timestamp",
        amount_column="amount",
        rolling_windows_days=(1.0,),
    )

    result = engineer_transaction_features(dataset, config)
    first = feature_map(result, 0)
    second = feature_map(result, 1)
    same_time = feature_map(result, 2)
    third_day = feature_map(result, 3)
    other_account = feature_map(result, 4)

    assert first["account_transaction_count_before"] == 0
    assert first["account_amount_mean_before"] is None
    assert second["account_transaction_count_before"] == 1
    assert same_time["account_transaction_count_before"] == 1
    assert second["account_amount_mean_before"] == 10
    assert same_time["account_amount_mean_before"] == 10
    assert third_day["account_transaction_count_before"] == 3
    assert third_day["account_amount_mean_before"] == pytest.approx(43)
    assert third_day["account_rolling_1d_count_before"] == 2
    assert third_day["account_rolling_1d_amount_mean_before"] == pytest.approx(59.5)
    assert other_account["account_transaction_count_before"] == 0
    assert result.records[0].row_index == 0
    assert dataset.rows == original_rows
    assert "strictly earlier" in result.metadata.prediction_time_assumption


def test_missing_amount_column_still_generates_frequency_features() -> None:
    dataset = make_dataset(
        ("entity", "when"),
        [("x", "2026-01-01"), ("x", "2026-01-02")],
    )

    result = engineer_transaction_features(
        dataset,
        TransactionFeatureConfig("entity", "when", rolling_windows_days=(1.0,)),
    )

    assert "entity_transaction_count_before" in result.metadata.generated_columns
    assert "entity_amount_mean_before" not in result.metadata.generated_columns
    assert result.metadata.unavailable_features
    assert feature_map(result, 1)["entity_transaction_count_before"] == 1


def test_missing_account_and_amount_values_are_reported() -> None:
    dataset = make_dataset(
        ("account", "timestamp", "amount"),
        [(None, "2026-01-01", None), ("a", "2026-01-02", "bad")],
    )

    result = engineer_transaction_features(
        dataset,
        TransactionFeatureConfig("account", "timestamp", "amount", rolling_windows_days=()),
    )

    assert result.metadata.missing_account_rows == 1
    assert result.metadata.missing_amount_or_invalid_rows == 2
    assert result.metadata.unavailable_features
    assert feature_map(result, 0)["account_transaction_count_before"] is None


def test_missing_required_columns_and_invalid_timestamps_are_rejected() -> None:
    dataset = make_dataset(("value",), [("a",), ("b",)])
    with pytest.raises(TransactionFeatureError, match="Required transaction columns"):
        engineer_transaction_features(dataset, TransactionFeatureConfig("account", "timestamp"))

    invalid_timestamp = make_dataset(("account", "when"), [("a", "2026-01-01"), ("a", None)])
    with pytest.raises(TransactionFeatureError, match="missing or invalid timestamp"):
        engineer_transaction_features(
            invalid_timestamp,
            TransactionFeatureConfig("account", "when", rolling_windows_days=()),
        )


def test_generated_features_cannot_overwrite_source_columns() -> None:
    dataset = make_dataset(
        ("account", "timestamp", "account_transaction_count_before"),
        [("a", "2026-01-01", "source")],
    )

    with pytest.raises(TransactionFeatureError, match="overwrite source columns"):
        engineer_transaction_features(
            dataset,
            TransactionFeatureConfig("account", "timestamp", rolling_windows_days=()),
        )
