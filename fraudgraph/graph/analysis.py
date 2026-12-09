"""Bounded descriptive graph statistics and explainable structural signals."""

import logging
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

import networkx as nx

from fraudgraph.graph.config import GraphConfig
from fraudgraph.graph.errors import GraphError
from fraudgraph.graph.schemas import GraphReport, HighDegreeEntity, SuspiciousPattern

logger = logging.getLogger(__name__)


def validate_graph(graph: nx.Graph) -> None:
    """Validate node types, relationship metadata, and nonnegative weights."""
    if graph.is_directed() or graph.is_multigraph():
        raise GraphError("Transaction relationship graphs must be undirected simple graphs.")
    for node, attributes in graph.nodes(data=True):
        if attributes.get("entity_type") not in {
            "account",
            "device",
            "merchant",
            "transaction",
            "ip",
        }:
            raise GraphError(f"Graph node {node!r} has an unsupported entity_type.")
    for left, right, attributes in graph.edges(data=True):
        weights = attributes.get("relationship_weights")
        if (
            not isinstance(weights, dict)
            or not weights
            or any(
                not isinstance(key, str) or type(value) is not int or value < 1
                for key, value in weights.items()
            )
        ):
            raise GraphError(f"Graph edge {left!r}-{right!r} has invalid relationship weights.")
        if attributes.get("weight") != sum(weights.values()):
            raise GraphError(f"Graph edge {left!r}-{right!r} has an inconsistent total weight.")


def analyze_graph(
    graph: nx.Graph,
    config: GraphConfig,
    source_name: str,
    missing_identifier_counts: tuple[tuple[str, int], ...] = (),
    duplicate_transaction_records: int = 0,
    warnings: tuple[str, ...] = (),
) -> GraphReport:
    """Summarize graph structure; patterns are evidence signals, never risk probabilities."""
    validate_graph(graph)
    node_counts = Counter(attributes["entity_type"] for _, attributes in graph.nodes(data=True))
    relationship_counts: Counter[str] = Counter()
    relation_link_weights: dict[str, list[int]] = defaultdict(list)
    for _, _, attributes in graph.edges(data=True):
        for name, count in attributes["relationship_weights"].items():
            relationship_counts[name] += count
            relation_link_weights[name].append(count)
    weighted_stats = tuple(
        (
            name,
            len(weights),
            sum(weights),
            min(weights),
            max(weights),
            sum(weights) / len(weights),
        )
        for name, weights in sorted(relation_link_weights.items())
    )
    components = sorted(
        nx.connected_components(graph), key=lambda values: (-len(values), min(values))
    )
    component_sizes = tuple(sorted((len(component) for component in components), reverse=True))
    largest_entities = (
        tuple(
            (_display_id(node, attributes, config.mask_identifiers), attributes["entity_type"])
            for node, attributes in sorted(
                ((node, graph.nodes[node]) for node in components[0]), key=lambda item: item[0]
            )[:20]
        )
        if components
        else ()
    )

    high_degree: list[HighDegreeEntity] = []
    for node, attributes in graph.nodes(data=True):
        if graph.degree(node) == 0:
            continue
        typed = Counter(graph.nodes[neighbor]["entity_type"] for neighbor in graph.neighbors(node))
        high_degree.append(
            HighDegreeEntity(
                entity_type=attributes["entity_type"],
                entity_id=_display_id(node, attributes, config.mask_identifiers),
                degree=int(graph.degree(node)),
                typed_degrees=tuple(sorted(typed.items())),
            )
        )
    high_degree.sort(key=lambda item: (-item.degree, item.entity_type, item.entity_id))

    patterns, pattern_warnings = _patterns(graph, config)
    logger.info(
        "Analyzed graph source=%s nodes=%d edges=%d components=%d patterns=%d",
        source_name,
        graph.number_of_nodes(),
        graph.number_of_edges(),
        len(components),
        len(patterns),
    )
    return GraphReport(
        source_name=source_name,
        analysis_mode="static_exploratory",
        predictive_safe=False,
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        node_counts_by_type=tuple(sorted(node_counts.items())),
        relationship_counts=tuple(sorted(relationship_counts.items())),
        weighted_relationship_stats=weighted_stats,
        connected_component_count=len(components),
        component_sizes=component_sizes,
        largest_component_entities=largest_entities,
        high_degree_entities=tuple(high_degree[:20]),
        suspicious_patterns=tuple(patterns),
        missing_identifier_counts=missing_identifier_counts,
        duplicate_transaction_records=duplicate_transaction_records,
        warnings=warnings + tuple(pattern_warnings),
    )


def _patterns(graph: nx.Graph, config: GraphConfig) -> tuple[list[SuspiciousPattern], list[str]]:
    patterns: list[SuspiciousPattern] = []
    warnings: list[str] = []
    account_devices: dict[str, set[str]] = defaultdict(set)
    account_merchants: dict[str, set[str]] = defaultdict(set)
    account_ips: dict[str, set[str]] = defaultdict(set)
    entity_accounts: dict[str, set[str]] = defaultdict(set)
    for account, attributes in graph.nodes(data=True):
        if attributes["entity_type"] != "account":
            continue
        for entity in graph.neighbors(account):
            relation_types = set(graph[account][entity]["relationship_weights"])
            kind = graph.nodes[entity]["entity_type"]
            if kind == "device" and "ACCOUNT_USES_DEVICE" in relation_types:
                account_devices[account].add(entity)
                entity_accounts[entity].add(account)
            elif kind == "merchant" and "ACCOUNT_VISITS_MERCHANT" in relation_types:
                account_merchants[account].add(entity)
                entity_accounts[entity].add(account)
            elif kind == "ip" and "ACCOUNT_CONNECTS_IP" in relation_types:
                account_ips[account].add(entity)
                entity_accounts[entity].add(account)

    for entity, accounts in entity_accounts.items():
        kind = graph.nodes[entity]["entity_type"]
        threshold = (
            config.suspicious_device_account_threshold
            if kind == "device"
            else config.suspicious_merchant_account_threshold
            if kind == "merchant"
            else config.suspicious_device_account_threshold
        )
        if len(accounts) >= threshold:
            patterns.append(
                SuspiciousPattern(
                    pattern_type=f"shared_{kind}",
                    entity_ids=(_display_id(entity, graph.nodes[entity], config.mask_identifiers),),
                    evidence={
                        "distinct_accounts": len(accounts),
                        "configured_threshold": threshold,
                    },
                    interpretation=(
                        f"This {kind} is associated with many accounts; this is a structural "
                        "signal, not a fraud finding."
                    ),
                )
            )
        if len(accounts) > config.max_accounts_per_shared_entity_analysis:
            warnings.append(
                f"Skipped pair expansion for a {kind} entity linked to {len(accounts)} accounts; "
                "the configured pair-analysis cap was exceeded."
            )

    for account, devices in account_devices.items():
        if len(devices) >= config.suspicious_account_device_threshold:
            patterns.append(
                SuspiciousPattern(
                    pattern_type="account_many_devices",
                    entity_ids=(
                        _display_id(account, graph.nodes[account], config.mask_identifiers),
                    ),
                    evidence={
                        "distinct_devices": len(devices),
                        "configured_threshold": config.suspicious_account_device_threshold,
                    },
                    interpretation=(
                        "This account has used many distinct devices; this alone does not "
                        "establish suspicious intent."
                    ),
                )
            )

    pair_budget = [config.max_account_pairs_analyzed]
    shared_device_pairs = _shared_pairs(
        entity_accounts, "device", graph, config, warnings, pair_budget
    )
    shared_merchant_pairs = _shared_pairs(
        entity_accounts, "merchant", graph, config, warnings, pair_budget
    )
    shared_ip_pairs = _shared_pairs(entity_accounts, "ip", graph, config, warnings, pair_budget)
    account_projection = nx.Graph()
    account_projection.add_nodes_from(
        account_devices.keys() | account_merchants.keys() | account_ips.keys()
    )
    for pair in shared_device_pairs.keys() | shared_merchant_pairs.keys() | shared_ip_pairs.keys():
        device_overlap = shared_device_pairs.get(pair, set())
        merchant_overlap = shared_merchant_pairs.get(pair, set())
        ip_overlap = shared_ip_pairs.get(pair, set())
        account_projection.add_edge(
            *pair,
            shared_devices=device_overlap,
            shared_merchants=merchant_overlap,
            shared_ips=ip_overlap,
        )
        patterns.append(
            SuspiciousPattern(
                pattern_type="accounts_share_entities",
                entity_ids=tuple(
                    _display_id(account, graph.nodes[account], config.mask_identifiers)
                    for account in pair
                ),
                evidence={
                    "shared_device_count": len(device_overlap),
                    "shared_merchant_count": len(merchant_overlap),
                    "shared_ip_count": len(ip_overlap),
                },
                interpretation=(
                    "These accounts are connected through shared entities; review the "
                    "underlying context."
                ),
            )
        )
        if (
            len(device_overlap) >= config.suspicious_combo_min_devices
            and len(merchant_overlap) >= config.suspicious_combo_min_merchants
        ):
            patterns.append(
                SuspiciousPattern(
                    pattern_type="accounts_share_devices_and_merchants",
                    entity_ids=tuple(
                        _display_id(account, graph.nodes[account], config.mask_identifiers)
                        for account in pair
                    ),
                    evidence={
                        "shared_device_count": len(device_overlap),
                        "shared_merchant_count": len(merchant_overlap),
                        "configured_minimum_shared_devices": config.suspicious_combo_min_devices,
                        "configured_minimum_shared_merchants": (
                            config.suspicious_combo_min_merchants
                        ),
                        "shared_devices": sorted(
                            _display_id(item, graph.nodes[item], config.mask_identifiers)
                            for item in device_overlap
                        ),
                        "shared_merchants": sorted(
                            _display_id(item, graph.nodes[item], config.mask_identifiers)
                            for item in merchant_overlap
                        ),
                    },
                    interpretation=(
                        "These accounts share both device and merchant connections; review "
                        "the underlying context."
                    ),
                )
            )

    for cluster in nx.connected_components(account_projection):
        if len(cluster) < config.suspicious_cluster_accounts_threshold:
            continue
        subgraph = account_projection.subgraph(cluster)
        density = nx.density(subgraph)
        if density >= config.suspicious_cluster_density_threshold:
            patterns.append(
                SuspiciousPattern(
                    pattern_type="dense_shared_entity_account_cluster",
                    entity_ids=tuple(
                        _display_id(node, graph.nodes[node], config.mask_identifiers)
                        for node in sorted(cluster)
                    ),
                    evidence={
                        "account_count": len(cluster),
                        "projection_density": density,
                        "configured_minimum_density": config.suspicious_cluster_density_threshold,
                    },
                    interpretation=(
                        "The account group has a dense shared-entity projection; this is a "
                        "review lead, not a fraud probability."
                    ),
                )
            )
    patterns.sort(key=lambda item: (item.pattern_type, item.entity_ids))
    return patterns, warnings


def _shared_pairs(entity_accounts, kind, graph, config, warnings, pair_budget):
    pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
    cap_warning = False
    for entity, accounts in sorted(entity_accounts.items()):
        if graph.nodes[entity]["entity_type"] != kind:
            continue
        if len(accounts) > config.max_accounts_per_shared_entity_analysis:
            continue
        for left, right in combinations(sorted(accounts), 2):
            if pair_budget[0] <= 0:
                if not cap_warning:
                    warnings.append(
                        "Shared-entity account-pair analysis reached max_account_pairs_analyzed; "
                        "remaining pair signals were not evaluated."
                    )
                    cap_warning = True
                return pairs
            pairs[(left, right)].add(entity)
            pair_budget[0] -= 1
    return pairs


def _display_id(node: str, attributes: dict[str, Any], mask: bool) -> str:
    if not mask:
        if attributes.get("synthetic_transaction"):
            return f"transaction:row:{attributes['source_identifier']}"
        return f"{attributes['entity_type']}:{attributes['source_identifier']}"
    digest = node.partition(":")[2]
    return f"{attributes['entity_type']}:{digest[:12]}"
