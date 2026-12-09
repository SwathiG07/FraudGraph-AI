"""Configuration for causal temporal features and anomaly detectors."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TemporalFeatureConfig:
    timestamp_column: str
    account_column: str | None = None
    amount_column: str | None = None
    merchant_column: str | None = None
    device_column: str | None = None
    rolling_windows_hours: tuple[float, ...] = (1.0, 24.0, 168.0)
    minimum_history: int = 3
    unusual_hour_fraction: float = 0.05

    def __post_init__(self) -> None:
        if not self.timestamp_column:
            raise ValueError("timestamp_column must be selected explicitly")
        selected = [
            value
            for value in (
                self.timestamp_column,
                self.account_column,
                self.amount_column,
                self.merchant_column,
                self.device_column,
            )
            if value is not None
        ]
        if len(set(selected)) != len(selected):
            raise ValueError("temporal source columns must be distinct")
        if not self.rolling_windows_hours or any(
            not math.isfinite(value) or value <= 0 for value in self.rolling_windows_hours
        ):
            raise ValueError("rolling windows must be finite positive hour values")
        if len(set(self.rolling_windows_hours)) != len(self.rolling_windows_hours):
            raise ValueError("rolling windows must not contain duplicates")
        if self.minimum_history < 1:
            raise ValueError("minimum_history must be positive")
        if not 0 <= self.unusual_hour_fraction <= 1:
            raise ValueError("unusual_hour_fraction must be between zero and one")


@dataclass(frozen=True)
class AnomalyConfig:
    contamination: float = 0.05
    random_state: int = 42
    n_estimators: int = 100
    n_neighbors: int = 20
    top_n: int = 20

    def __post_init__(self) -> None:
        if not 0 < self.contamination <= 0.5:
            raise ValueError("contamination must be in (0, 0.5]")
        if self.n_estimators < 10 or self.n_neighbors < 2 or self.top_n < 1:
            raise ValueError("detector limits must be positive (n_estimators >= 10)")
