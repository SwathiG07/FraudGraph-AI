"""As-of-transaction graph features with timestamp-batch and split isolation."""

import logging
from collections import defaultdict
from dataclasses import dataclass, field

from fraudgraph.features.transactions import parse_transaction_timestamp
from fraudgraph.graph.config import GraphConfig
from fraudgraph.graph.errors import GraphError, GraphResourceLimitError
from fraudgraph.graph.schemas import (
    GraphFeatureMetadata,
    GraphFeatureResult,
    HistoricalGraphFeatureRecord,
)
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.schemas import DataSplit

logger = logging.getLogger(__name__)
_ENTITY_ROLES = ("account", "device", "merchant", "ip")
_FEATURE_NAMES = (
    "graph_prior_account_transaction_count",
    "graph_prior_account_distinct_device_count",
    "graph_prior_account_distinct_merchant_count",
    "graph_prior_device_distinct_account_count",
    "graph_prior_merchant_distinct_account_count",
    "graph_prior_ip_distinct_account_count",
    "graph_prior_account_shared_device_count",
    "graph_prior_account_shared_merchant_count",
    "graph_prior_account_shared_ip_count",
    "graph_prior_related_account_count",
)


@dataclass
class _History:
    account_transactions: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    account_devices: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    account_merchants: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    account_ips: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    device_accounts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    merchant_accounts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    ip_accounts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))


def build_historical_graph_features(
    dataset: TabularDataset,
    config: GraphConfig,
    split: DataSplit | None = None,
) -> GraphFeatureResult:
    """Create row-aligned historical features using only strictly earlier events.

    A supplied Phase 2 split isolates history by partition order (train, then
    validation, then test), so later partitions cannot influence earlier ones.
    Equal-timestamp events are all scored against the same pre-batch history.
    Without a split, features remain as-of-time but are marked unsafe for fitting
    predictive train/validation/test pipelines.
    """
    if config.timestamp_column is None:
        raise GraphError(
            "Historical graph features require an explicitly configured timestamp_column."
        )
    if config.timestamp_column not in dataset.columns:
        raise GraphError(
            f"Timestamp column {config.timestamp_column!r} is missing from the dataset."
        )
    if dataset.row_count > config.max_rows:
        raise GraphError(
            f"Dataset has {dataset.row_count} rows; graph feature row limit is {config.max_rows}."
        )
    historical_state_estimate = dataset.row_count * (512 if split is not None else 256)
    if historical_state_estimate > config.max_estimated_memory_bytes:
        raise GraphResourceLimitError(
            f"Historical graph feature state is estimated at {historical_state_estimate} bytes; "
            f"configured memory budget is {config.max_estimated_memory_bytes} bytes."
        )
    if split is not None and split.row_count != dataset.row_count:
        raise GraphError("DataSplit row_count must match the source dataset exactly.")
    if split is not None and split.target_column in {
        config.account_column,
        config.device_column,
        config.merchant_column,
        config.transaction_id_column,
        config.timestamp_column,
        config.ip_column,
    }:
        raise GraphError("The DataSplit target column cannot be used to construct graph features.")

    mappings = {role: column for role, column in config.column_mappings if role in _ENTITY_ROLES}
    positions = {name: index for index, name in enumerate(dataset.columns)}
    column_indexes: dict[str, int] = {}
    unavailable: list[str] = []
    missing_counts: dict[str, int] = {}
    for role, column in mappings.items():
        if column is None:
            unavailable.append(
                f"{_role_features(role)} unavailable because no {role} column was configured."
            )
        elif column not in positions:
            unavailable.append(
                f"{_role_features(role)} unavailable because configured column "
                f"{column!r} is missing."
            )
        else:
            column_indexes[role] = positions[column]
            missing_counts[role] = sum(
                _clean(row[positions[column]]) is None for row in dataset.rows
            )

    timestamp_index = positions[config.timestamp_column]
    timestamps = tuple(parse_transaction_timestamp(row[timestamp_index]) for row in dataset.rows)
    invalid = sum(timestamp is None for timestamp in timestamps)
    if invalid:
        raise GraphError(
            f"Cannot build historical graph features: {config.timestamp_column!r} has "
            f"{invalid} missing or invalid timestamp value(s). Use static graph "
            "analysis for exploratory work."
        )
    if split is None:
        partition_by_row = (0,) * dataset.row_count
        histories = [_History()]
    else:
        partition_by_row = _partition_ranks(split)
        histories = [_History(), _History(), _History()]

    ordered = sorted(range(dataset.row_count), key=lambda index: (timestamps[index], index))
    output: list[dict[str, int | float | None]] = [
        dict.fromkeys(_FEATURE_NAMES) for _ in dataset.rows
    ]
    cursor = 0
    while cursor < len(ordered):
        group_end = cursor + 1
        current_time = timestamps[ordered[cursor]]
        while group_end < len(ordered) and timestamps[ordered[group_end]] == current_time:
            group_end += 1
        group = ordered[cursor:group_end]

        for row_index in group:
            row = dataset.rows[row_index]
            entities = {
                role: _clean(row[column_index]) if role in column_indexes else None
                for role, column_index in column_indexes.items()
            }
            history = histories[partition_by_row[row_index]]
            account = entities.get("account")
            device = entities.get("device")
            merchant = entities.get("merchant")
            ip = entities.get("ip")
            values: dict[str, int | float | None] = {
                _FEATURE_NAMES[0]: history.account_transactions[account] if account else None,
                _FEATURE_NAMES[1]: len(history.account_devices[account])
                if account and "device" in column_indexes
                else None,
                _FEATURE_NAMES[2]: len(history.account_merchants[account])
                if account and "merchant" in column_indexes
                else None,
                _FEATURE_NAMES[3]: len(history.device_accounts[device]) if device else None,
                _FEATURE_NAMES[4]: len(history.merchant_accounts[merchant]) if merchant else None,
                _FEATURE_NAMES[5]: len(history.ip_accounts[ip]) if ip else None,
                _FEATURE_NAMES[6]: _shared_entity_count(history, account, "device")
                if account and "device" in column_indexes
                else None,
                _FEATURE_NAMES[7]: _shared_entity_count(history, account, "merchant")
                if account and "merchant" in column_indexes
                else None,
                _FEATURE_NAMES[8]: _shared_entity_count(history, account, "ip")
                if account and "ip" in column_indexes
                else None,
                _FEATURE_NAMES[9]: _related_account_count(history, account) if account else None,
            }
            output[row_index] = values

        # Apply every equal-time event only after all rows in the batch have been scored.
        for row_index in group:
            row = dataset.rows[row_index]
            entities = {
                role: _clean(row[column_index]) if role in column_indexes else None
                for role, column_index in column_indexes.items()
            }
            account = entities.get("account")
            if not account:
                continue
            targets = range(partition_by_row[row_index], len(histories)) if split else (0,)
            for state_index in targets:
                history = histories[state_index]
                history.account_transactions[account] += 1
                for role, account_map, reverse_map in (
                    ("device", history.account_devices, history.device_accounts),
                    ("merchant", history.account_merchants, history.merchant_accounts),
                    ("ip", history.account_ips, history.ip_accounts),
                ):
                    entity = entities.get(role)
                    if entity:
                        account_map[account].add(entity)
                        reverse_map[entity].add(account)
        cursor = group_end

    if not column_indexes:
        unavailable.append(
            "No entity identifier columns are available; historical graph features are null."
        )
    predictive_safe = split is not None
    warning = (
        "Timestamps are interpreted as UTC when timezone-naive. Identifiers and "
        "timestamps must be available at prediction time. "
        "Equal-time events are excluded from one another's history."
    )
    if not predictive_safe:
        warning += (
            " No partition isolation was supplied; do not use these features for "
            "train/validation/test model fitting."
        )
    logger.info(
        "Built historical graph features source=%s rows=%d partition_isolation=%s",
        dataset.source_name,
        dataset.row_count,
        predictive_safe,
    )
    return GraphFeatureResult(
        records=tuple(
            HistoricalGraphFeatureRecord(index, tuple(output[index].items()))
            for index in range(dataset.row_count)
        ),
        metadata=GraphFeatureMetadata(
            source_name=dataset.source_name,
            generated_columns=_FEATURE_NAMES,
            unavailable_features=tuple(unavailable),
            missing_identifier_counts=tuple(sorted(missing_counts.items())),
            row_count=dataset.row_count,
            timestamp_column=config.timestamp_column,
            partition_isolation=predictive_safe,
            predictive_safe=predictive_safe,
            split_strategy=split.strategy if split else None,
            partition_row_counts=(
                (
                    ("training", len(split.train_indices)),
                    ("validation", len(split.validation_indices)),
                    ("test", len(split.test_indices)),
                )
                if split
                else ()
            ),
            prediction_time_assumption=warning,
        ),
    )


def _partition_ranks(split: DataSplit) -> tuple[int, ...]:
    ranks = [-1] * split.row_count
    for rank, indices in enumerate(
        (split.train_indices, split.validation_indices, split.test_indices)
    ):
        for index in indices:
            ranks[index] = rank
    if any(rank < 0 for rank in ranks):
        raise GraphError("DataSplit must assign every row to exactly one partition.")
    return tuple(ranks)


def _shared_entity_count(history: _History, account: str, role: str) -> int:
    if role == "device":
        account_entities, entity_accounts = history.account_devices, history.device_accounts
    elif role == "merchant":
        account_entities, entity_accounts = history.account_merchants, history.merchant_accounts
    else:
        account_entities, entity_accounts = history.account_ips, history.ip_accounts
    return sum(len(entity_accounts[entity] - {account}) > 0 for entity in account_entities[account])


def _related_account_count(history: _History, account: str) -> int:
    related: set[str] = set()
    for entities, reverse in (
        (history.account_devices, history.device_accounts),
        (history.account_merchants, history.merchant_accounts),
        (history.account_ips, history.ip_accounts),
    ):
        for entity in entities[account]:
            related.update(reverse[entity] - {account})
    return len(related)


def _role_features(role: str) -> str:
    return {
        "account": "account history and account sharing features",
        "device": "device history and shared-device features",
        "merchant": "merchant history and shared-merchant features",
        "ip": "IP history and shared-IP features",
    }[role]


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None
