"""Reproducible train/validation/test splitting."""

from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
from sklearn.model_selection import train_test_split

from fraudgraph.ingestion import profile_dataset
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.config import SplitConfig
from fraudgraph.preprocessing.errors import PreprocessingError
from fraudgraph.preprocessing.schemas import DataSplit

_TIMESTAMP_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d-%m-%Y")


def split_dataset(
    dataset: TabularDataset,
    target_column: str,
    config: SplitConfig | None = None,
) -> DataSplit:
    """Partition rows without fitting any preprocessing transformations."""
    settings = config or SplitConfig()
    if target_column not in dataset.columns:
        raise PreprocessingError(f"Target column {target_column!r} is not present in the dataset.")
    target_index = dataset.columns.index(target_column)
    targets = [row[target_index] for row in dataset.rows]
    if any(value is None for value in targets):
        raise PreprocessingError(
            f"Target column {target_column!r} has missing labels; resolve them before splitting."
        )
    if dataset.row_count < 3:
        raise PreprocessingError(
            "At least three rows are required to create non-empty train, validation, and test sets."
        )

    target_profile = profile_dataset(dataset, target_column=target_column).target_analysis
    if target_profile is None:
        raise PreprocessingError(
            "Target profiling failed; a target column is required for splitting."
        )
    if settings.strategy == "auto":
        strategy = "stratified" if target_profile.task_type == "classification" else "random"
    else:
        strategy = settings.strategy
    if strategy == "stratified" and target_profile.task_type != "classification":
        raise PreprocessingError(
            "Stratified splitting requires a low-cardinality classification target."
        )

    train_size, validation_size, test_size = _partition_sizes(dataset.row_count, settings)
    indices = list(range(dataset.row_count))
    timestamp_column = None
    if strategy == "chronological":
        timestamp_column = settings.timestamp_column
        if timestamp_column not in dataset.columns:
            raise PreprocessingError(
                f"Timestamp column {timestamp_column!r} is not present in the dataset."
            )
        timestamp_index = dataset.columns.index(timestamp_column)
        parsed = [_parse_timestamp(row[timestamp_index]) for row in dataset.rows]
        if any(value is None for value in parsed):
            raise PreprocessingError(
                f"Timestamp column {timestamp_column!r} must contain a valid timestamp "
                "for every row."
            )
        ordered = sorted(indices, key=lambda index: (parsed[index], index))
        train = ordered[:train_size]
        validation = ordered[train_size : train_size + validation_size]
        test = ordered[train_size + validation_size :]
    elif strategy == "stratified":
        labels = [str(value) for value in targets]
        train, validation, test = _stratified_three_way(
            labels,
            settings.train_fraction,
            settings.validation_fraction,
            settings.test_fraction,
            settings.random_state,
        )
    else:
        train, holdout = train_test_split(
            indices,
            test_size=validation_size + test_size,
            random_state=settings.random_state,
        )
        validation, test = train_test_split(
            holdout,
            test_size=test_size,
            random_state=settings.random_state + 1,
        )

    if strategy == "chronological":
        train_indices = tuple(train)
        validation_indices = tuple(validation)
        test_indices = tuple(test)
    else:
        train_indices = tuple(sorted(train))
        validation_indices = tuple(sorted(validation))
        test_indices = tuple(sorted(test))
    return DataSplit(
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        strategy=strategy,
        row_count=dataset.row_count,
        target_column=target_column,
        target_task=target_profile.task_type,
        timestamp_column=timestamp_column,
    )


def _partition_sizes(row_count: int, config: SplitConfig) -> tuple[int, int, int]:
    train = max(1, round(row_count * config.train_fraction))
    validation = max(1, round(row_count * config.validation_fraction))
    test = row_count - train - validation
    while test < 1:
        if train >= validation and train > 1:
            train -= 1
        elif validation > 1:
            validation -= 1
        else:
            raise PreprocessingError(
                "Split proportions cannot make all three partitions non-empty."
            )
        test = row_count - train - validation
    return train, validation, test


def _parse_timestamp(value: str | None) -> datetime | None:
    if value is None or not value.strip():
        return None
    candidate = value.strip()
    try:
        parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
        for date_format in _TIMESTAMP_FORMATS:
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


def _stratified_three_way(
    labels: list[str],
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    random_state: int,
) -> tuple[list[int], list[int], list[int]]:
    class_rows: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        class_rows[label].append(index)
    rare_classes = [label for label, rows in class_rows.items() if len(rows) < 3]
    if rare_classes:
        raise PreprocessingError(
            "Stratified three-way splitting needs at least three rows per class; "
            f"undersized classes: {sorted(rare_classes)}. Increase the dataset size "
            "or use a non-stratified strategy."
        )

    fractions = (train_fraction, validation_fraction, test_fraction)
    partitions: list[list[int]] = [[], [], []]
    rng = np.random.default_rng(random_state)
    for class_label in sorted(class_rows):
        class_indices = np.asarray(class_rows[class_label], dtype=np.int64)
        rng.shuffle(class_indices)
        count = len(class_indices)
        raw_sizes = [count * fraction for fraction in fractions]
        allocated = [max(1, int(np.floor(size))) for size in raw_sizes]
        while sum(allocated) > count:
            reducible = [index for index, size in enumerate(allocated) if size > 1]
            if not reducible:
                raise PreprocessingError("Class counts cannot populate all three split partitions.")
            smallest_remainder = min(raw_sizes[index] - allocated[index] for index in reducible)
            selected = [
                index
                for index in reducible
                if raw_sizes[index] - allocated[index] == smallest_remainder
            ][0]
            allocated[selected] -= 1
        while sum(allocated) < count:
            selected = max(range(3), key=lambda index: raw_sizes[index] - allocated[index])
            allocated[selected] += 1

        start = 0
        for partition, size in zip(partitions, allocated, strict=True):
            partition.extend(int(index) for index in class_indices[start : start + size])
            start += size
    return partitions[0], partitions[1], partitions[2]
