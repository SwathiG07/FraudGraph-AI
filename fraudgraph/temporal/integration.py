"""Optional row-aligned integration with Phase 2 and Phase 5 features."""

from fraudgraph.graph.features import append_engineered_features
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.temporal.errors import TemporalError
from fraudgraph.temporal.schemas import TemporalFeatureResult


def append_temporal_features(
    dataset: TabularDataset,
    result: TemporalFeatureResult,
    allow_unsafe: bool = False,
) -> TabularDataset:
    """Append causal features to a new dataset, retaining Phase 2/5 alignment rules."""
    if result.metadata.row_count != dataset.row_count:
        raise TemporalError("Temporal feature row count does not match the source dataset.")
    if not result.metadata.predictive_safe and not allow_unsafe:
        raise TemporalError(
            "Temporal features without partition isolation are exploratory only. "
            "Supply a Phase 2 DataSplit before appending for predictive use."
        )
    try:
        return append_engineered_features(dataset, result.records)
    except ValueError as exc:
        raise TemporalError(f"Could not append temporal features: {exc}") from exc
