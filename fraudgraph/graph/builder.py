"""Deterministic heterogeneous transaction graph construction."""

import hashlib
import logging
from collections import Counter

import networkx as nx

from fraudgraph.graph.analysis import analyze_graph
from fraudgraph.graph.config import GraphConfig
from fraudgraph.graph.errors import GraphResourceLimitError
from fraudgraph.graph.schemas import GraphBuildResult
from fraudgraph.ingestion.schemas import TabularDataset

logger = logging.getLogger(__name__)
_ENTITY_ROLES = ("account", "device", "merchant", "ip")


def build_transaction_graph(
    dataset: TabularDataset, config: GraphConfig | None = None
) -> GraphBuildResult:
    """Build a static, typed graph without modifying or interpreting target labels."""
    settings = config or GraphConfig()
    if dataset.row_count > settings.max_rows:
        raise GraphResourceLimitError(
            f"Dataset has {dataset.row_count} rows; graph row limit is {settings.max_rows}."
        )
    positions = {column: dataset.columns.index(column) for column in dataset.columns}
    warnings: list[str] = []
    if not settings.mask_identifiers:
        warnings.append("Identifier masking is disabled; reports may contain raw identifiers.")
    indexes: dict[str, int] = {}
    missing_counts: Counter[str] = Counter()
    for role, column in settings.column_mappings:
        if role == "timestamp":
            continue
        if column is None:
            continue
        if column not in positions:
            warnings.append(
                f"Configured {role} column {column!r} is absent; that relationship was skipped."
            )
        else:
            indexes[role] = positions[column]

    graph = nx.Graph()
    graph.graph.update(
        {
            "source_name": dataset.source_name,
            "analysis_mode": "static_exploratory",
            "predictive_safe": False,
        }
    )
    row_transactions: list[str] = []
    duplicate_transaction_records = 0

    def add_node(
        entity_type: str,
        identifier: str,
        source_row: int,
        deterministic: bool = True,
    ) -> str:
        node_id = (
            _node_id(entity_type, identifier, settings.hash_salt)
            if deterministic
            else f"transaction:row:{source_row}"
        )
        if node_id not in graph:
            if graph.number_of_nodes() >= settings.max_nodes:
                raise GraphResourceLimitError(
                    f"Graph node limit of {settings.max_nodes} would be exceeded."
                )
            _check_memory_budget(
                graph.number_of_nodes() + 1,
                graph.number_of_edges(),
                settings.max_estimated_memory_bytes,
            )
            graph.add_node(
                node_id,
                entity_type=entity_type,
                source_identifier=identifier,
                source_rows=[source_row],
                synthetic_transaction=entity_type == "transaction" and not deterministic,
            )
        else:
            graph.nodes[node_id]["source_rows"].append(source_row)
        return node_id

    def add_relationship(left: str, right: str, relationship: str, event_id: str) -> None:
        new_edge = not graph.has_edge(left, right)
        if new_edge and graph.number_of_edges() >= settings.max_edges:
            raise GraphResourceLimitError(
                f"Graph edge limit of {settings.max_edges} would be exceeded."
            )
        if new_edge:
            _check_memory_budget(
                graph.number_of_nodes(),
                graph.number_of_edges() + 1,
                settings.max_estimated_memory_bytes,
            )
        if new_edge:
            graph.add_edge(left, right, relationship_weights={}, observed_events=set(), weight=0)
        edge = graph[left][right]
        observations = edge["observed_events"]
        relationship_weights = edge["relationship_weights"]
        event_key = f"{relationship}\x1f{event_id}"
        if event_key in observations:
            return
        observations.add(event_key)
        relationship_weights[relationship] = relationship_weights.get(relationship, 0) + 1
        edge["weight"] += 1

    for row_index, row in enumerate(dataset.rows):
        transaction_identifier = (
            _clean(row[indexes["transaction"]]) if "transaction" in indexes else None
        )
        if transaction_identifier is None:
            if "transaction" in indexes:
                missing_counts["transaction"] += 1
            transaction_node = add_node(
                "transaction", str(row_index), row_index, deterministic=False
            )
        else:
            transaction_node = add_node("transaction", transaction_identifier, row_index)
            if len(graph.nodes[transaction_node]["source_rows"]) > 1:
                duplicate_transaction_records += 1
        event_id = transaction_node
        row_transactions.append(transaction_node)

        entity_nodes: dict[str, str] = {}
        for role in _ENTITY_ROLES:
            if role not in indexes:
                continue
            identifier = _clean(row[indexes[role]])
            if identifier is None:
                missing_counts[role] += 1
                continue
            entity_nodes[role] = add_node(role, identifier, row_index)

        if "account" in entity_nodes:
            add_relationship(
                entity_nodes["account"], transaction_node, "ACCOUNT_INITIATES_TRANSACTION", event_id
            )
        if "device" in entity_nodes:
            if "account" in entity_nodes:
                add_relationship(
                    entity_nodes["account"], entity_nodes["device"], "ACCOUNT_USES_DEVICE", event_id
                )
            add_relationship(
                transaction_node, entity_nodes["device"], "TRANSACTION_USES_DEVICE", event_id
            )
        if "merchant" in entity_nodes:
            if "account" in entity_nodes:
                add_relationship(
                    entity_nodes["account"],
                    entity_nodes["merchant"],
                    "ACCOUNT_VISITS_MERCHANT",
                    event_id,
                )
            add_relationship(
                transaction_node,
                entity_nodes["merchant"],
                "TRANSACTION_OCCURS_AT_MERCHANT",
                event_id,
            )
        if "ip" in entity_nodes:
            if "account" in entity_nodes:
                add_relationship(
                    entity_nodes["account"], entity_nodes["ip"], "ACCOUNT_CONNECTS_IP", event_id
                )
            add_relationship(
                transaction_node, entity_nodes["ip"], "TRANSACTION_CONNECTS_IP", event_id
            )

    for role, column in settings.column_mappings:
        if column and role != "timestamp" and column not in positions:
            continue
        if column and role in _ENTITY_ROLES and role not in indexes:
            warnings.append(
                f"No {role} relationships were added because {column!r} is not mapped "
                "in the dataset."
            )
    if not any(role in indexes for role in _ENTITY_ROLES):
        warnings.append(
            "No entity identifier columns were configured; the result contains "
            "transaction nodes only."
        )
    if settings.timestamp_column is None:
        warnings.append(
            "No timestamp was selected; this static graph is exploratory and unsuitable "
            "as predictive history features."
        )
    elif settings.timestamp_column not in positions:
        warnings.append(
            f"Configured timestamp column {settings.timestamp_column!r} is absent; "
            "graph remains static and exploratory."
        )
    else:
        warnings.append(
            "This report is static over the supplied rows; use the historical feature "
            "builder for as-of-transaction predictive features."
        )

    logger.info(
        "Built static transaction graph source=%s rows=%d nodes=%d edges=%d",
        dataset.source_name,
        dataset.row_count,
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
    report = analyze_graph(
        graph,
        settings,
        source_name=dataset.source_name,
        missing_identifier_counts=tuple(sorted(missing_counts.items())),
        duplicate_transaction_records=duplicate_transaction_records,
        warnings=tuple(warnings),
    )
    return GraphBuildResult(graph, report, tuple(row_transactions), settings.mask_identifiers)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _node_id(entity_type: str, identifier: str, salt: str) -> str:
    digest = hashlib.sha256(f"{salt}\x1f{entity_type}\x1f{identifier}".encode("utf-8")).hexdigest()
    return f"{entity_type}:{digest}"


def _check_memory_budget(node_count: int, edge_count: int, maximum_bytes: int) -> None:
    # Approximate graph structure only; Python allocator and identifier size add overhead.
    estimate = node_count * 2048 + edge_count * 1024
    if estimate > maximum_bytes:
        raise GraphResourceLimitError(
            f"Estimated graph structure needs about {estimate} bytes; configured memory "
            f"budget is {maximum_bytes} bytes."
        )
