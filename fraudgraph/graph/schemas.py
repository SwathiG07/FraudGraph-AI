"""Validated JSON-oriented graph and feature result schemas."""

from dataclasses import asdict, dataclass
from typing import Any

import networkx as nx


@dataclass(frozen=True)
class HighDegreeEntity:
    entity_type: str
    entity_id: str
    degree: int
    typed_degrees: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class SuspiciousPattern:
    pattern_type: str
    entity_ids: tuple[str, ...]
    evidence: dict[str, Any]
    interpretation: str


@dataclass(frozen=True)
class GraphReport:
    source_name: str
    analysis_mode: str
    predictive_safe: bool
    node_count: int
    edge_count: int
    node_counts_by_type: tuple[tuple[str, int], ...]
    relationship_counts: tuple[tuple[str, int], ...]
    weighted_relationship_stats: tuple[tuple[str, int, int, int, int, float], ...]
    connected_component_count: int
    component_sizes: tuple[int, ...]
    largest_component_entities: tuple[tuple[str, str], ...]
    high_degree_entities: tuple[HighDegreeEntity, ...]
    suspicious_patterns: tuple[SuspiciousPattern, ...]
    missing_identifier_counts: tuple[tuple[str, int], ...]
    duplicate_transaction_records: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GraphBuildResult:
    graph: nx.Graph
    report: GraphReport
    row_transaction_nodes: tuple[str, ...]
    mask_identifiers: bool

    def to_dict(self) -> dict[str, object]:
        nodes = [
            {
                "id": node_id,
                "entity_type": attributes["entity_type"],
            }
            for node_id, attributes in sorted(self.graph.nodes(data=True))
        ]
        edges = []
        for left, right, attributes in sorted(
            self.graph.edges(data=True), key=lambda item: (item[0], item[1])
        ):
            edges.append(
                {
                    "source": left,
                    "target": right,
                    "relationships": dict(sorted(attributes["relationship_weights"].items())),
                    "weight": int(attributes["weight"]),
                }
            )
        return {
            "report": self.report.to_dict(),
            "nodes": nodes,
            "edges": edges,
            "row_transaction_nodes": list(self.row_transaction_nodes),
        }


@dataclass(frozen=True)
class HistoricalGraphFeatureRecord:
    row_index: int
    values: tuple[tuple[str, int | float | None], ...]


@dataclass(frozen=True)
class GraphFeatureMetadata:
    source_name: str
    generated_columns: tuple[str, ...]
    unavailable_features: tuple[str, ...]
    missing_identifier_counts: tuple[tuple[str, int], ...]
    row_count: int
    timestamp_column: str
    partition_isolation: bool
    predictive_safe: bool
    split_strategy: str | None
    partition_row_counts: tuple[tuple[str, int], ...]
    prediction_time_assumption: str


@dataclass(frozen=True)
class GraphFeatureResult:
    records: tuple[HistoricalGraphFeatureRecord, ...]
    metadata: GraphFeatureMetadata

    def to_dict(self) -> dict[str, object]:
        return {"metadata": asdict(self.metadata), "records": [asdict(row) for row in self.records]}
