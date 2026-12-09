"""Typed transaction relationship graphs and leakage-aware graph features."""

from fraudgraph.graph.analysis import analyze_graph, validate_graph
from fraudgraph.graph.builder import build_transaction_graph
from fraudgraph.graph.config import GraphConfig
from fraudgraph.graph.errors import GraphError, GraphResourceLimitError
from fraudgraph.graph.features import append_engineered_features, append_graph_features
from fraudgraph.graph.historical import build_historical_graph_features
from fraudgraph.graph.schemas import (
    GraphBuildResult,
    GraphFeatureResult,
    GraphReport,
    HistoricalGraphFeatureRecord,
)

__all__ = [
    "GraphBuildResult",
    "GraphConfig",
    "GraphError",
    "GraphFeatureResult",
    "GraphReport",
    "GraphResourceLimitError",
    "HistoricalGraphFeatureRecord",
    "analyze_graph",
    "append_engineered_features",
    "append_graph_features",
    "build_historical_graph_features",
    "build_transaction_graph",
    "validate_graph",
]
