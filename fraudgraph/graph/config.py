"""Validated source mappings, analysis thresholds and resource limits."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GraphConfig:
    account_column: str | None = None
    device_column: str | None = None
    merchant_column: str | None = None
    transaction_id_column: str | None = None
    timestamp_column: str | None = None
    ip_column: str | None = None
    target_column: str | None = None
    max_rows: int = 250_000
    max_estimated_memory_bytes: int = 1_073_741_824
    max_nodes: int = 500_000
    max_edges: int = 1_000_000
    max_accounts_per_shared_entity_analysis: int = 1_000
    max_account_pairs_analyzed: int = 100_000
    suspicious_device_account_threshold: int = 3
    suspicious_merchant_account_threshold: int = 5
    suspicious_account_device_threshold: int = 5
    suspicious_cluster_accounts_threshold: int = 3
    suspicious_combo_min_devices: int = 1
    suspicious_combo_min_merchants: int = 1
    suspicious_cluster_density_threshold: float = 0.5
    mask_identifiers: bool = True
    hash_salt: str = ""

    def __post_init__(self) -> None:
        columns = [
            value
            for value in (
                self.account_column,
                self.device_column,
                self.merchant_column,
                self.transaction_id_column,
                self.timestamp_column,
                self.ip_column,
            )
            if value is not None
        ]
        if any(
            value is not None and not isinstance(value, str)
            for value in (
                self.account_column,
                self.device_column,
                self.merchant_column,
                self.transaction_id_column,
                self.timestamp_column,
                self.ip_column,
                self.target_column,
            )
        ):
            raise ValueError("configured source-column mappings must be strings or None")
        if any(not column.strip() for column in columns):
            raise ValueError("configured source-column names must not be empty")
        if self.target_column and self.target_column in {
            self.account_column,
            self.device_column,
            self.merchant_column,
            self.transaction_id_column,
            self.timestamp_column,
            self.ip_column,
        }:
            raise ValueError("target_column must not be used as a graph identifier or timestamp")
        if self.target_column is not None and not self.target_column.strip():
            raise ValueError("target_column must not be empty")
        if len(set(columns)) != len(columns):
            raise ValueError("each graph role must map to a distinct source column")
        for value, name in (
            (self.max_rows, "max_rows"),
            (self.max_estimated_memory_bytes, "max_estimated_memory_bytes"),
            (self.max_nodes, "max_nodes"),
            (self.max_edges, "max_edges"),
            (
                self.max_accounts_per_shared_entity_analysis,
                "max_accounts_per_shared_entity_analysis",
            ),
            (self.max_account_pairs_analyzed, "max_account_pairs_analyzed"),
            (self.suspicious_device_account_threshold, "suspicious_device_account_threshold"),
            (self.suspicious_merchant_account_threshold, "suspicious_merchant_account_threshold"),
            (self.suspicious_account_device_threshold, "suspicious_account_device_threshold"),
            (self.suspicious_cluster_accounts_threshold, "suspicious_cluster_accounts_threshold"),
            (self.suspicious_combo_min_devices, "suspicious_combo_min_devices"),
            (self.suspicious_combo_min_merchants, "suspicious_combo_min_merchants"),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not math.isfinite(self.suspicious_cluster_density_threshold)
            or not 0 < self.suspicious_cluster_density_threshold <= 1
        ):
            raise ValueError("suspicious_cluster_density_threshold must be in (0, 1]")
        if type(self.mask_identifiers) is not bool or not isinstance(self.hash_salt, str):
            raise ValueError("mask_identifiers must be bool and hash_salt must be a string")

    @property
    def column_mappings(self) -> tuple[tuple[str, str | None], ...]:
        return (
            ("account", self.account_column),
            ("device", self.device_column),
            ("merchant", self.merchant_column),
            ("transaction", self.transaction_id_column),
            ("timestamp", self.timestamp_column),
            ("ip", self.ip_column),
        )
