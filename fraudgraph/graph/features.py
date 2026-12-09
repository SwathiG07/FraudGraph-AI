"""Row-aligned feature integration with existing Phase 2 result records."""

import math
from typing import Any

from fraudgraph.graph.errors import GraphError
from fraudgraph.graph.schemas import GraphFeatureResult
from fraudgraph.ingestion.schemas import TabularDataset


def append_graph_features(
    dataset: TabularDataset,
    result: GraphFeatureResult,
    allow_unsafe: bool = False,
) -> TabularDataset:
    """Append historical graph columns to a new immutable dataset representation."""
    if not result.metadata.predictive_safe and not allow_unsafe:
        raise GraphError(
            "Graph features without partition isolation are exploratory only. "
            "Supply a Phase 2 DataSplit before appending for predictive use."
        )
    return append_engineered_features(dataset, result.records)


def append_engineered_features(dataset: TabularDataset, *record_sets: Any) -> TabularDataset:
    """Append any row-indexed Phase 2 or graph feature records without reordering rows.

    Each record must expose `row_index` and `values` (a sequence of name/value
    pairs), matching the existing transaction-feature schema. The input object
    and source rows are never modified.
    """
    if not record_sets:
        raise GraphError("At least one engineered feature record set is required.")
    additions: list[dict[str, int | float | None]] = [dict() for _ in dataset.rows]
    for records in record_sets:
        if len(records) != dataset.row_count:
            raise GraphError("Feature record row count does not match the source dataset.")
        seen_rows: set[int] = set()
        for record in records:
            index = record.row_index
            if type(index) is not int or not 0 <= index < dataset.row_count or index in seen_rows:
                raise GraphError("Feature records must contain unique valid row indexes.")
            seen_rows.add(index)
            for name, value in record.values:
                if not name or not isinstance(name, str):
                    raise GraphError("Engineered feature names must be non-empty strings.")
                if value is not None and (
                    type(value) not in {int, float} or not math.isfinite(float(value))
                ):
                    raise GraphError(f"Feature {name!r} has a non-finite or unsupported value.")
                if name in additions[index]:
                    raise GraphError(
                        f"Feature {name!r} is duplicated across engineered record sets."
                    )
                additions[index][name] = value
        if seen_rows != set(range(dataset.row_count)):
            raise GraphError("Every engineered feature record set must preserve all source rows.")

    feature_names = tuple(additions[0]) if additions else ()
    if any(tuple(row) != feature_names for row in additions):
        raise GraphError("Engineered feature names and order must be consistent for every row.")
    collisions = set(feature_names) & set(dataset.columns)
    if collisions:
        raise GraphError(
            f"Engineered features would overwrite source columns: {sorted(collisions)}."
        )
    rows = tuple(
        source_row + tuple(_stringify(additions[index][name]) for name in feature_names)
        for index, source_row in enumerate(dataset.rows)
    )
    return TabularDataset(
        source_name=dataset.source_name,
        columns=dataset.columns + feature_names,
        rows=rows,
        size_bytes=dataset.size_bytes,
        file_format=dataset.file_format,
    )


def _stringify(value: int | float | None) -> str | None:
    if value is None:
        return None
    if type(value) is int:
        return str(value)
    return format(value, ".17g")
