"""Train-only fitted transformations built from scikit-learn pipelines."""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

from fraudgraph.ingestion import profile_dataset
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.config import PreprocessingConfig, SplitConfig
from fraudgraph.preprocessing.errors import PreprocessingError
from fraudgraph.preprocessing.schemas import (
    DroppedFeature,
    FeatureMetadata,
    PreprocessedData,
    PreprocessingManifest,
)
from fraudgraph.preprocessing.splitting import split_dataset

_DATETIME_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M",
)


class FittedPreprocessor:
    """A fitted transformation artifact; all learned state comes from training rows."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()
        self.pipeline: Pipeline | None = None
        self.manifest: PreprocessingManifest | None = None
        self._all_missing_categories: frozenset[str] = frozenset()

    @property
    def is_fitted(self) -> bool:
        return self.pipeline is not None and self.manifest is not None

    def fit(
        self,
        dataset: TabularDataset,
        target_column: str,
        training_indices: tuple[int, ...] | list[int],
    ) -> "FittedPreprocessor":
        """Fit the complete pipeline on the supplied training indices only."""
        indexes = tuple(training_indices)
        if not indexes:
            raise PreprocessingError("At least one training row is required to fit preprocessing.")
        if len(set(indexes)) != len(indexes) or any(
            type(index) is not int or index < 0 or index >= dataset.row_count for index in indexes
        ):
            raise PreprocessingError("Training indices must be unique valid row positions.")
        if target_column not in dataset.columns:
            raise PreprocessingError(
                f"Target column {target_column!r} is not present in the dataset."
            )

        candidate_features = tuple(column for column in dataset.columns if column != target_column)
        if target_column in self.config.exclude_columns:
            raise PreprocessingError("The target column cannot be listed as an excluded feature.")
        dropped: list[DroppedFeature] = []
        if self.config.include_columns is not None:
            unknown = set(self.config.include_columns) - set(dataset.columns)
            if unknown:
                raise PreprocessingError(f"Included columns do not exist: {sorted(unknown)}.")
            if target_column in self.config.include_columns:
                raise PreprocessingError(
                    "The target column cannot be included as an input feature."
                )
            dropped.extend(
                DroppedFeature(name, "not selected by the explicit include_columns setting")
                for name in candidate_features
                if name not in self.config.include_columns
            )
        excluded_unknown = set(self.config.exclude_columns) - set(dataset.columns)
        if excluded_unknown:
            raise PreprocessingError(f"Excluded columns do not exist: {sorted(excluded_unknown)}.")
        dropped.extend(
            DroppedFeature(name, "explicitly excluded by configuration")
            for name in candidate_features
            if name in self.config.exclude_columns
        )
        available_features = tuple(
            column
            for column in candidate_features
            if column not in self.config.exclude_columns
            and (self.config.include_columns is None or column in self.config.include_columns)
        )
        if not available_features:
            raise PreprocessingError(
                "No input features remain after applying the feature configuration."
            )

        training_rows = tuple(dataset.rows[index] for index in indexes)
        training_dataset = TabularDataset(
            source_name=dataset.source_name,
            columns=dataset.columns,
            rows=training_rows,
            size_bytes=dataset.size_bytes,
            file_format=dataset.file_format,
        )
        training_profile = profile_dataset(training_dataset, target_column=target_column)
        profiles = {column.name: column for column in training_profile.columns}
        kept: list[str] = []
        for name in available_features:
            if self.config.drop_constant_features and profiles[name].constant:
                dropped.append(DroppedFeature(name, "constant in training rows"))
            else:
                kept.append(name)
        if not kept:
            raise PreprocessingError(
                "No features remain after training-only constant and explicit feature filtering. "
                "Review the dropped-feature metadata inputs or disable constant-column filtering."
            )

        input_types = tuple((name, profiles[name].inferred_type) for name in kept)
        numeric = tuple(name for name, kind in input_types if kind == "numerical")
        categorical = tuple(
            name for name, kind in input_types if kind in {"categorical", "unknown"}
        )
        datetimes = tuple(name for name, kind in input_types if kind == "datetime")
        self._all_missing_categories = frozenset(
            name for name in categorical if profiles[name].count == profiles[name].missing_count
        )

        transformers: list[tuple[str, Pipeline, list[int]]] = []
        positions = {name: index for index, name in enumerate(kept)}
        if numeric:
            numeric_steps: list[tuple[str, Any]] = [
                ("imputer", SimpleImputer(strategy=self.config.numerical_imputation)),
            ]
            scaler = _make_scaler(self.config.numerical_scaling)
            if scaler is not None:
                numeric_steps.append(("scaler", scaler))
            transformers.append(
                ("numeric", Pipeline(numeric_steps), [positions[name] for name in numeric])
            )
        if datetimes:
            datetime_steps: list[tuple[str, Any]] = [
                (
                    "to_epoch_seconds",
                    FunctionTransformer(
                        _datetime_to_epoch_seconds,
                        validate=False,
                        feature_names_out="one-to-one",
                    ),
                ),
                ("imputer", SimpleImputer(strategy=self.config.numerical_imputation)),
            ]
            scaler = _make_scaler(self.config.numerical_scaling)
            if scaler is not None:
                datetime_steps.append(("scaler", scaler))
            transformers.append(
                ("datetime", Pipeline(datetime_steps), [positions[name] for name in datetimes])
            )
        if categorical:
            categorical_imputer = SimpleImputer(
                missing_values=None,
                strategy=self.config.categorical_imputation,
                fill_value=(
                    self.config.categorical_missing_value
                    if self.config.categorical_imputation == "constant"
                    else None
                ),
                keep_empty_features=True,
            )
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                max_categories=self.config.max_categories_per_feature,
                sparse_output=True,
                dtype=np.float64,
            )
            transformers.append(
                (
                    "categorical",
                    Pipeline([("imputer", categorical_imputer), ("encoder", encoder)]),
                    [positions[name] for name in categorical],
                )
            )

        column_transformer = ColumnTransformer(
            transformers,
            remainder="drop",
            sparse_threshold=1.0,
            verbose_feature_names_out=True,
        )
        steps: list[tuple[str, Any]] = [("columns", column_transformer)]
        if self.config.variance_threshold is not None:
            steps.append(
                ("variance_filter", VarianceThreshold(threshold=self.config.variance_threshold))
            )
        self.pipeline = Pipeline(steps)
        matrix = _make_matrix(
            dataset,
            indexes,
            tuple(kept),
            dict(input_types),
            self._all_missing_categories,
            self.config,
        )
        try:
            self.pipeline.fit(matrix)
            source_names = np.asarray(kept, dtype=object)
            transformed_names = tuple(
                str(name) for name in self.pipeline.get_feature_names_out(source_names)
            )
            unfiltered_names = tuple(
                str(name)
                for name in column_transformer.get_feature_names_out(input_features=source_names)
            )
        except (ValueError, TypeError) as exc:
            self.pipeline = None
            raise PreprocessingError(
                "Preprocessing could not fit on the training partition. Check feature values and "
                "filter thresholds; no validation or test rows were used."
            ) from exc
        if not transformed_names:
            self.pipeline = None
            raise PreprocessingError("Feature filtering removed every transformed feature.")
        transformed_set = set(transformed_names)
        dropped.extend(
            DroppedFeature(
                name,
                f"below variance threshold {self.config.variance_threshold} on training rows",
            )
            for name in unfiltered_names
            if name not in transformed_set
        )

        self.manifest = PreprocessingManifest(
            version=1,
            config=self.config,
            metadata=FeatureMetadata(
                target_column=target_column,
                input_features=tuple(kept),
                input_types=input_types,
                numeric_features=numeric,
                categorical_features=categorical,
                datetime_features=datetimes,
                dropped_features=tuple(dropped),
                transformed_feature_names=transformed_names,
                training_row_count=len(indexes),
                training_indices=indexes,
            ),
        )
        return self

    def transform(
        self,
        dataset: TabularDataset,
        row_indices: tuple[int, ...] | list[int] | None = None,
    ) -> Any:
        """Apply the already-fitted pipeline; this method learns no new state."""
        if not self.is_fitted or self.manifest is None or self.pipeline is None:
            raise PreprocessingError(
                "Fit the preprocessor on training rows before transforming data."
            )
        metadata = self.manifest.metadata
        missing = set(metadata.input_features) - set(dataset.columns)
        if missing:
            raise PreprocessingError(f"Required input features are missing: {sorted(missing)}.")
        permitted_extra = (
            set(self.config.exclude_columns)
            | {item.name for item in metadata.dropped_features}
            | {metadata.target_column}
        )
        unexpected = set(dataset.columns) - set(metadata.input_features) - permitted_extra
        if unexpected:
            raise PreprocessingError(
                f"Unexpected input columns would be ignored: {sorted(unexpected)}. "
                "Update the feature configuration explicitly before inference."
            )
        indexes = tuple(range(dataset.row_count)) if row_indices is None else tuple(row_indices)
        if any(
            type(index) is not int or index < 0 or index >= dataset.row_count for index in indexes
        ):
            raise PreprocessingError("Transform indices must be valid row positions.")
        matrix = _make_matrix(
            dataset,
            indexes,
            metadata.input_features,
            dict(metadata.input_types),
            self._all_missing_categories,
            self.config,
        )
        try:
            return self.pipeline.transform(matrix)
        except (ValueError, TypeError) as exc:
            raise PreprocessingError(
                "Input rows could not be transformed using the fitted schema."
            ) from exc

    def save(self, path: str | Path) -> None:
        """Save the fitted pipeline and manifest as a trusted local joblib artifact."""
        if not self.is_fitted:
            raise PreprocessingError("Fit the preprocessor before saving it.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> "FittedPreprocessor":
        """Load a trusted local artifact; never load joblib files from untrusted sources."""
        artifact = joblib.load(path)
        if not isinstance(artifact, cls) or not artifact.is_fitted:
            raise PreprocessingError("The file does not contain a fitted FraudGraph preprocessor.")
        return artifact


def prepare_dataset(
    dataset: TabularDataset,
    target_column: str,
    preprocessing_config: PreprocessingConfig | None = None,
    split_config: SplitConfig | None = None,
) -> PreprocessedData:
    """Split, fit on train only, then transform train, validation, and test rows."""
    config = preprocessing_config or PreprocessingConfig()
    split = split_dataset(dataset, target_column, split_config)
    preprocessor = FittedPreprocessor(config).fit(dataset, target_column, split.train_indices)
    X_train = preprocessor.transform(dataset, split.train_indices)
    X_validation = preprocessor.transform(dataset, split.validation_indices)
    X_test = preprocessor.transform(dataset, split.test_indices)
    target_index = dataset.columns.index(target_column)
    y_train = _target_array(dataset, split.train_indices, target_index, split.target_task)
    y_validation = _target_array(dataset, split.validation_indices, target_index, split.target_task)
    y_test = _target_array(dataset, split.test_indices, target_index, split.target_task)

    weights: tuple[tuple[str, float], ...] = ()
    if config.imbalance_strategy == "balanced_class_weight":
        if split.target_task != "classification":
            raise PreprocessingError(
                "Balanced class weights are only available for classification targets."
            )
        counts = Counter(str(value) for value in y_train)
        total = len(y_train)
        weights = tuple(
            (label, total / (len(counts) * count)) for label, count in sorted(counts.items())
        )

    if preprocessor.manifest is None:
        raise PreprocessingError("Preprocessing manifest was not produced after fitting.")
    return PreprocessedData(
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
        split=split,
        manifest=preprocessor.manifest,
        fitted_preprocessor=preprocessor,
        class_weights=weights,
    )


def _make_scaler(strategy: str) -> Any | None:
    if strategy == "standard":
        return StandardScaler()
    if strategy == "minmax":
        return MinMaxScaler()
    return None


def _make_matrix(
    dataset: TabularDataset,
    indices: tuple[int, ...],
    features: tuple[str, ...],
    feature_types: dict[str, str],
    all_missing_categories: frozenset[str],
    config: PreprocessingConfig,
) -> np.ndarray:
    positions = {name: dataset.columns.index(name) for name in features}
    matrix: list[list[object]] = []
    for index in indices:
        row: list[object] = []
        for name in features:
            value = dataset.rows[index][positions[name]]
            kind = feature_types[name]
            if kind == "numerical":
                try:
                    parsed = float(value) if value is not None else np.nan
                    row.append(parsed if np.isfinite(parsed) else np.nan)
                except (TypeError, ValueError):
                    row.append(np.nan)
            elif name in all_missing_categories and value is None:
                row.append(config.categorical_missing_value)
            elif value is None:
                row.append(None)
            else:
                row.append(value.strip())
        matrix.append(row)
    return np.asarray(matrix, dtype=object).reshape(len(indices), len(features))


def _datetime_to_epoch_seconds(values: np.ndarray) -> np.ndarray:
    """Convert known-at-prediction-time timestamps to UTC epoch seconds."""
    matrix = np.asarray(values, dtype=object)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    result = np.full(matrix.shape, np.nan, dtype=np.float64)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            parsed = _parse_datetime(value)
            if parsed is not None:
                result[row_index, column_index] = parsed.timestamp()
    return result


def _parse_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        parsed = None
        for date_format in _DATETIME_FORMATS:
            try:
                parsed = datetime.strptime(str(value).strip(), date_format)
                break
            except ValueError:
                continue
        if parsed is None:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _target_array(
    dataset: TabularDataset,
    indices: tuple[int, ...],
    target_index: int,
    task: str,
) -> np.ndarray:
    values = [dataset.rows[index][target_index] for index in indices]
    if any(value is None for value in values):
        raise PreprocessingError("Target labels must be present in every split partition.")
    if task == "regression":
        try:
            return np.asarray([float(value) for value in values], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise PreprocessingError(
                "Regression targets must contain finite numeric values."
            ) from exc
    return np.asarray(values, dtype=object)
