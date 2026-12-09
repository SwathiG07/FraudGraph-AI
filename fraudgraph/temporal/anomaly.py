"""Train-only Isolation Forest, novelty LOF and robust statistical detectors."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.schemas import DataSplit
from fraudgraph.temporal.config import AnomalyConfig
from fraudgraph.temporal.errors import AnomalyError
from fraudgraph.temporal.schemas import AnomalyRecord, AnomalyReport, TemporalFeatureResult


@dataclass(frozen=True)
class FittedAnomalyDetector:
    """Reusable fitted detector with training-only imputation and feature filtering."""

    algorithm: str
    feature_columns: tuple[str, ...]
    medians: tuple[float, ...]
    retained_columns: tuple[str, ...]
    robust_centers: tuple[float, ...]
    robust_scales: tuple[float, ...]
    estimator: IsolationForest | LocalOutlierFactor | None
    config: AnomalyConfig
    training_row_count: int
    target_column: str


def fit_anomaly_detector(
    dataset: TabularDataset,
    split: DataSplit,
    feature_columns: tuple[str, ...],
    algorithm: str = "isolation_forest",
    config: AnomalyConfig | None = None,
) -> FittedAnomalyDetector:
    """Fit all learned state exclusively from Phase 2 training indices.

    Target columns are always excluded and explicitly selected feature columns
    cannot include the split target. Validation and test rows are not inspected
    during imputation, constant filtering, robust baseline fitting or model fit.
    """
    settings = config or AnomalyConfig()
    if algorithm not in {"isolation_forest", "lof", "statistical"}:
        raise AnomalyError("algorithm must be isolation_forest, lof, or statistical")
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise AnomalyError("Select one or more unique numeric feature columns explicitly.")
    if split.row_count != dataset.row_count:
        raise AnomalyError("DataSplit row_count must match the source dataset exactly.")
    if split.target_column in feature_columns:
        raise AnomalyError("The target column cannot be used as an anomaly-model input feature.")
    missing = set(feature_columns) - set(dataset.columns)
    if missing:
        raise AnomalyError(f"Selected anomaly features are missing: {sorted(missing)}.")
    if len(split.train_indices) < 2:
        raise AnomalyError("At least two training rows are required to fit anomaly detection.")

    raw = _matrix(dataset, feature_columns)
    train = raw[np.asarray(split.train_indices, dtype=np.int64)]
    medians = np.asarray(
        [
            np.nanmedian(train[:, index]) if np.isfinite(train[:, index]).any() else np.nan
            for index in range(train.shape[1])
        ],
        dtype=float,
    )
    if not np.isfinite(medians).all():
        unusable = [feature_columns[i] for i, value in enumerate(medians) if not np.isfinite(value)]
        raise AnomalyError(f"Training data has no numeric values for features: {unusable}.")
    train = np.where(np.isfinite(train), train, medians)
    varying = np.ptp(train, axis=0) > 0
    if not varying.any():
        raise AnomalyError(
            "Selected training features are constant; no anomaly model can be fitted."
        )
    retained = tuple(name for name, keep in zip(feature_columns, varying, strict=True) if keep)
    train = train[:, varying]
    centers = np.median(train, axis=0)
    deviations = np.median(np.abs(train - centers), axis=0) * 1.4826
    deviations = np.where(deviations > 0, deviations, np.std(train, axis=0))
    deviations = np.where(deviations > 0, deviations, 1.0)
    estimator = None
    if algorithm == "isolation_forest":
        estimator = IsolationForest(
            contamination=settings.contamination,
            random_state=settings.random_state,
            n_estimators=settings.n_estimators,
            n_jobs=1,
        ).fit(train)
    elif algorithm == "lof":
        if len(train) < 3:
            raise AnomalyError("LOF novelty detection needs at least three training rows.")
        estimator = LocalOutlierFactor(
            n_neighbors=min(settings.n_neighbors, len(train) - 1),
            contamination=settings.contamination,
            novelty=True,
            n_jobs=1,
        ).fit(train)
    return FittedAnomalyDetector(
        algorithm=algorithm,
        feature_columns=feature_columns,
        medians=tuple(float(value) for value in medians),
        retained_columns=retained,
        robust_centers=tuple(float(value) for value in centers),
        robust_scales=tuple(float(value) for value in deviations),
        estimator=estimator,
        config=settings,
        training_row_count=len(split.train_indices),
        target_column=split.target_column,
    )


def score_anomaly_detector(
    detector: FittedAnomalyDetector,
    dataset: TabularDataset,
    split: DataSplit | None = None,
    partition: str = "test",
    temporal_features: TemporalFeatureResult | None = None,
    account_column: str | None = None,
    mask_identifiers: bool = True,
    hash_salt: str = "",
) -> AnomalyReport:
    """Score a holdout partition or independent inference rows without refitting."""
    if split is None:
        if partition != "inference":
            raise AnomalyError(
                "Scoring without a Phase 2 split is allowed only for partition='inference'."
            )
        indexes = tuple(range(dataset.row_count))
    else:
        if split.row_count != dataset.row_count:
            raise AnomalyError("DataSplit row_count must match the source dataset exactly.")
        if partition not in {"training", "validation", "test"}:
            raise AnomalyError("A supplied split supports training, validation, or test scoring.")
        if detector.target_column != split.target_column:
            raise AnomalyError("Detector and split target metadata do not match.")
        indexes = {
            "training": split.train_indices,
            "validation": split.validation_indices,
            "test": split.test_indices,
        }[partition]
    if not indexes:
        raise AnomalyError(f"The {partition} partition is empty.")
    raw = _matrix(dataset, detector.feature_columns)
    medians = np.asarray(detector.medians)
    selected = raw[np.asarray(indexes, dtype=np.int64)]
    selected = np.where(np.isfinite(selected), selected, medians)
    mask = np.asarray([name in detector.retained_columns for name in detector.feature_columns])
    selected = selected[:, mask]
    centers = np.asarray(detector.robust_centers)
    scales = np.asarray(detector.robust_scales)
    if detector.algorithm == "statistical":
        z_values = np.abs((selected - centers) / scales)
        scores = np.max(z_values, axis=1)
        labels = scores >= 3.5
    else:
        assert detector.estimator is not None
        scores = -detector.estimator.score_samples(selected)
        labels = detector.estimator.predict(selected) == -1
        z_values = np.abs((selected - centers) / scales)
    finite_scores = np.asarray(scores, dtype=float)
    records = []
    temporal_by_row = (
        {record.row_index: dict(record.values) for record in temporal_features.records}
        if temporal_features is not None
        else {}
    )
    account_index = (
        dataset.columns.index(account_column) if account_column in dataset.columns else None
    )
    for local_index, (row_index, score, is_anomaly) in enumerate(
        zip(indexes, finite_scores, labels, strict=True)
    ):
        evidence = tuple(
            f"{name} is {z_values[local_index, feature_index]:.1f} robust standard deviations "
            "from the training baseline"
            for feature_index, name in enumerate(detector.retained_columns)
            if z_values[local_index, feature_index] >= 3.5
        )
        behavioral = _behavioral_evidence(temporal_by_row.get(int(row_index), {}))
        identifier = None
        if account_index is not None and dataset.rows[row_index][account_index]:
            raw_identifier = dataset.rows[row_index][account_index]
            identifier = (
                "acct_"
                + hashlib.sha256((hash_salt + raw_identifier).encode("utf-8")).hexdigest()[:12]
                if mask_identifiers
                else raw_identifier
            )
        records.append(
            AnomalyRecord(
                int(row_index),
                partition,
                float(score),
                bool(is_anomaly),
                evidence + behavioral,
                identifier,
            )
        )
    ordered = sorted(
        (record for record in records if record.is_anomaly),
        key=lambda row: row.score,
        reverse=True,
    )
    count = int(sum(bool(value) for value in labels))
    return AnomalyReport(
        algorithm=detector.algorithm,
        feature_columns=detector.retained_columns,
        training_row_count=detector.training_row_count,
        scored_partition=partition,
        scored_row_count=len(indexes),
        anomaly_count=count,
        anomaly_proportion=count / len(indexes),
        score_minimum=float(np.min(finite_scores)),
        score_median=float(np.median(finite_scores)),
        score_maximum=float(np.max(finite_scores)),
        top_records=tuple(ordered[: detector.config.top_n]),
        configuration={
            "contamination": detector.config.contamination,
            "random_state": detector.config.random_state,
            "n_estimators": detector.config.n_estimators,
            "n_neighbors": detector.config.n_neighbors,
            "top_n": detector.config.top_n,
            "training_imputation_medians": dict(
                zip(detector.feature_columns, detector.medians, strict=True)
            ),
            "constant_features_dropped": sorted(
                set(detector.feature_columns) - set(detector.retained_columns)
            ),
            "scoring_mode": "novelty" if detector.algorithm == "lof" else "held-out scoring",
        },
        warnings=(
            "Anomaly flags describe deviations; they do not establish fraud.",
            "Anomaly scores are uncalibrated and must not be interpreted as fraud probabilities.",
            "Behavioral evidence is heuristic; review prediction-time data availability.",
        ),
    )


def _behavioral_evidence(values: dict[str, float | int | None]) -> tuple[str, ...]:
    """Produce readable historical behavior evidence without assigning fraud probability."""
    evidence: list[str] = []
    amount_z = values.get("temporal_amount_deviation_z")
    if amount_z is not None and abs(float(amount_z)) >= 3:
        evidence.append(
            f"Amount deviates {float(amount_z):.1f} standard deviations from prior account amounts"
        )
    if values.get("temporal_unusual_hour") == 1:
        evidence.append("Transaction hour is rare in the account's prior activity")
    for key, label in (
        ("temporal_prior_merchant_count", "Merchant"),
        ("temporal_prior_device_count", "Device"),
    ):
        if values.get(key) == 0:
            evidence.append(f"New {label.lower()} compared with prior account activity")
    for key, change in values.items():
        if key.endswith("_frequency_change") and change is not None and change >= 3:
            label = key.removeprefix("temporal_").removesuffix("_frequency_change")
            evidence.append(
                f"{label} transaction count increased by {int(change)} over its preceding window"
            )
    if len(evidence) >= 2:
        evidence.append("Multiple historical behavioral deviations occurred together")
    return tuple(evidence)


def _matrix(dataset: TabularDataset, feature_columns: tuple[str, ...]) -> np.ndarray:
    positions = []
    for column in feature_columns:
        if column not in dataset.columns:
            raise AnomalyError(f"Selected anomaly feature {column!r} is missing from the dataset.")
        positions.append(dataset.columns.index(column))
    values: list[list[float]] = []
    for row in dataset.rows:
        converted = []
        for index in positions:
            try:
                number = float(row[index]) if row[index] is not None else math.nan
            except (TypeError, ValueError):
                number = math.nan
            converted.append(number if math.isfinite(number) else math.nan)
        values.append(converted)
    return np.asarray(values, dtype=float)
