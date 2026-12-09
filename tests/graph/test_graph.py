"""Deterministic tests for static and historical graph intelligence."""

import json

import networkx as nx
import pytest

from fraudgraph.features import TransactionFeatureConfig, engineer_transaction_features
from fraudgraph.graph import (
    GraphConfig,
    GraphError,
    GraphResourceLimitError,
    append_engineered_features,
    append_graph_features,
    build_historical_graph_features,
    build_transaction_graph,
    validate_graph,
)
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.schemas import DataSplit


def _dataset(rows=None):
    if rows is None:
        rows = (
            ("a1", "d1", "m1", "tx1", "2024-01-01T00:00:00Z", "1"),
            ("a2", "d1", "m1", "tx2", "2024-01-02T00:00:00Z", "0"),
            ("a3", "d1", "m2", "tx3", "2024-01-03T00:00:00Z", "0"),
            ("a1", "d2", "m1", "tx4", "2024-01-04T00:00:00Z", "0"),
            (None, "d1", "m3", "tx5", "2024-01-05T00:00:00Z", "0"),
        )
    return TabularDataset(
        "graph-sample.csv",
        ("account", "device", "merchant", "transaction", "timestamp", "label"),
        tuple(rows),
        0,
        "csv",
    )


def _config(**overrides):
    values = {
        "account_column": "account",
        "device_column": "device",
        "merchant_column": "merchant",
        "transaction_id_column": "transaction",
        "timestamp_column": "timestamp",
        "suspicious_device_account_threshold": 3,
        "suspicious_account_device_threshold": 2,
    }
    values.update(overrides)
    return GraphConfig(**values)


def _split(row_count=6):
    return DataSplit(
        train_indices=(0, 1),
        validation_indices=(2, 3),
        test_indices=tuple(range(4, row_count)),
        strategy="random",
        row_count=row_count,
        target_column="label",
        target_task="classification",
    )


def test_graph_construction_typed_edges_stats_and_structural_evidence():
    dataset = _dataset()
    result = build_transaction_graph(dataset, _config())
    assert isinstance(result.graph, nx.Graph)
    assert result.report.analysis_mode == "static_exploratory"
    assert not result.report.predictive_safe
    assert dict(result.report.node_counts_by_type)["account"] == 3
    assert dict(result.report.relationship_counts)["ACCOUNT_USES_DEVICE"] == 4
    assert result.graph.number_of_edges() == result.report.edge_count
    assert result.report.connected_component_count == 1
    patterns = {item.pattern_type for item in result.report.suspicious_patterns}
    assert "shared_device" in patterns
    assert "accounts_share_entities" in patterns
    assert "accounts_share_devices_and_merchants" in patterns
    assert "account_many_devices" in patterns
    assert "dense_shared_entity_account_cluster" in patterns
    assert any("static" in warning for warning in result.report.warnings)
    assert result.report.weighted_relationship_stats


def test_missing_ids_are_not_shared_entities_and_sensitive_ids_are_masked():
    rows = (
        (None, "", "m1", "tx1", "2024-01-01", "0"),
        (None, None, "m1", "tx2", "2024-01-02", "0"),
    )
    result = build_transaction_graph(_dataset(rows), _config())
    assert dict(result.report.missing_identifier_counts)["account"] == 2
    assert dict(result.report.node_counts_by_type).get("account", 0) == 0
    serialized = json.dumps(result.to_dict())
    assert "transaction:tx1" not in serialized and "account:a1" not in serialized
    assert len({node for node in result.row_transaction_nodes}) == 2

    unmasked = build_transaction_graph(_dataset(), _config(mask_identifiers=False))
    report_json = json.dumps(unmasked.report.to_dict())
    assert "a1" in report_json


def test_duplicate_transaction_ids_share_node_and_do_not_double_count_edges():
    base = _dataset()
    duplicated_rows = base.rows + (base.rows[0],)
    duplicated = TabularDataset(base.source_name, base.columns, duplicated_rows, 0, "csv")
    result = build_transaction_graph(duplicated, _config())
    transactions = [
        attributes
        for _, attributes in result.graph.nodes(data=True)
        if attributes["entity_type"] == "transaction"
    ]
    tx1 = next(
        attributes for attributes in transactions if attributes["source_identifier"] == "tx1"
    )
    assert len(tx1["source_rows"]) == 2
    assert result.report.duplicate_transaction_records == 1
    assert dict(result.report.relationship_counts)["ACCOUNT_USES_DEVICE"] == 4


def test_unmapped_columns_and_resource_limits_are_reported():
    result = build_transaction_graph(_dataset(), GraphConfig(account_column="unknown", max_rows=10))
    assert result.report.node_count == 5
    assert result.report.connected_component_count == 5
    assert any("unknown" in warning for warning in result.report.warnings)
    with pytest.raises(GraphResourceLimitError, match="row limit"):
        build_transaction_graph(_dataset(), _config(max_rows=2))
    with pytest.raises(GraphResourceLimitError, match="node limit"):
        build_transaction_graph(_dataset(), _config(max_nodes=2))
    with pytest.raises(GraphResourceLimitError, match="edge limit"):
        build_transaction_graph(_dataset(), _config(max_edges=1))
    with pytest.raises(GraphResourceLimitError, match="memory budget"):
        build_transaction_graph(_dataset(), _config(max_estimated_memory_bytes=1))


def test_graph_config_rejects_ambiguous_column_mapping():
    with pytest.raises(ValueError, match="distinct"):
        GraphConfig(account_column="identifier", device_column="identifier")
    with pytest.raises(ValueError, match="target_column"):
        GraphConfig(account_column="label", target_column="label")


def test_graph_validation_rejects_inconsistent_edge_weights():
    graph = nx.Graph()
    graph.add_node("account:x", entity_type="account")
    graph.add_node("device:y", entity_type="device")
    graph.add_edge(
        "account:x",
        "device:y",
        relationship_weights={"ACCOUNT_USES_DEVICE": 2},
        weight=1,
    )
    with pytest.raises(GraphError, match="inconsistent"):
        validate_graph(graph)


def test_historical_features_are_row_aligned_and_exclude_same_time_and_future_rows():
    rows = (
        ("a", "d0", "m0", "tx0", "2024-01-02T00:00:00Z", "0"),
        ("a", "d1", "m1", "tx1", "2024-01-01T00:00:00Z", "0"),
        ("a", "d2", "m2", "tx2", "2024-01-03T00:00:00Z", "1"),
        ("b", "d0", "m0", "tx3", "2024-01-04T00:00:00Z", "0"),
        ("a", "d9", "m9", "tx4", "2024-01-01T00:00:00Z", "0"),
        ("b", "d8", "m8", "tx5", "2024-01-04T00:00:00Z", "0"),
    )
    dataset = _dataset(rows)
    result = build_historical_graph_features(dataset, _config(), split=_split())
    values = [dict(record.values) for record in result.records]
    assert [record.row_index for record in result.records] == list(range(dataset.row_count))
    # Training row 0 sees only training row 1, even though test row 4 is earlier.
    assert values[0]["graph_prior_account_transaction_count"] == 1
    # The two rows at Jan 4 do not contribute to one another's history.
    assert values[3]["graph_prior_account_transaction_count"] == 0
    assert values[5]["graph_prior_account_transaction_count"] == 0
    assert result.metadata.partition_isolation and result.metadata.predictive_safe
    relabeled_rows = tuple(row[:-1] + (("1" if row[-1] == "0" else "0"),) for row in rows)
    relabeled = build_historical_graph_features(_dataset(relabeled_rows), _config(), split=_split())
    assert result.records == relabeled.records


def test_future_addition_cannot_change_prior_historical_features():
    source = _dataset()
    first = build_historical_graph_features(source, _config(), split=_split(5))
    extra = ("a1", "d1", "m1", "future", "2030-01-01T00:00:00Z", "1")
    expanded = _dataset(source.rows + (extra,))
    expanded_split = DataSplit(
        train_indices=(0, 1),
        validation_indices=(2, 3),
        test_indices=(4, 5),
        strategy="random",
        row_count=6,
        target_column="label",
        target_task="classification",
    )
    second = build_historical_graph_features(expanded, _config(), split=expanded_split)
    assert first.records[0].values == second.records[0].values
    assert first.records[1].values == second.records[1].values


def test_historical_features_reject_missing_timestamps_and_mark_unpartitioned_unsafe():
    rows = list(_dataset().rows)
    rows[1] = (rows[1][0], rows[1][1], rows[1][2], rows[1][3], None, rows[1][5])
    broken = _dataset(tuple(rows))
    with pytest.raises(GraphError, match="missing or invalid timestamp"):
        build_historical_graph_features(broken, _config())
    exploratory = build_historical_graph_features(_dataset(), _config())
    assert not exploratory.metadata.predictive_safe
    assert any(
        "do not use" in warning for warning in (exploratory.metadata.prediction_time_assumption,)
    )
    with pytest.raises(GraphError, match="partition isolation"):
        append_graph_features(_dataset(), exploratory)
    with pytest.raises(GraphError, match="target column"):
        build_historical_graph_features(
            _dataset(),
            GraphConfig(account_column="label", timestamp_column="timestamp"),
            split=_split(5),
        )


def test_engineered_features_combine_with_phase2_records_without_mutation():
    source = _dataset()
    original_rows = source.rows
    phase2 = engineer_transaction_features(
        source, TransactionFeatureConfig(account_column="account", timestamp_column="timestamp")
    )
    graph_features = build_historical_graph_features(
        source,
        _config(),
        split=DataSplit(
            train_indices=(0, 1, 2),
            validation_indices=(3,),
            test_indices=(4,),
            strategy="chronological",
            row_count=5,
            target_column="label",
            target_task="classification",
            timestamp_column="timestamp",
        ),
    )
    combined = append_engineered_features(source, phase2.records, graph_features.records)
    assert source.rows == original_rows
    assert combined.row_count == source.row_count
    assert combined.rows[0][: len(source.columns)] == source.rows[0]
    assert "account_transaction_count_before" in combined.columns
    assert "graph_prior_account_transaction_count" in combined.columns
    assert combined.rows[0][combined.columns.index("graph_prior_account_transaction_count")] == "0"


def test_feature_append_rejects_collisions_and_misalignment():
    source = _dataset()
    result = build_historical_graph_features(source, _config(), split=_split(5))
    with pytest.raises(GraphError, match="row count"):
        append_engineered_features(source, result.records[:-1])
    with pytest.raises(GraphError, match="duplicated"):
        append_engineered_features(source, result.records, result.records)


def test_graph_cli_success_and_invalid_mapping(tmp_path, capsys):
    from main import main

    path = tmp_path / "transactions.csv"
    path.write_text(
        "account,device,merchant,transaction,timestamp,label\n"
        "a1,d1,m1,t1,2024-01-01,0\n"
        "a2,d1,m1,t2,2024-01-02,1\n"
        "a3,d2,m2,t3,2024-01-03,0\n",
        encoding="utf-8",
    )
    output = tmp_path / "graph.json"
    assert (
        main(
            [
                "graph-build",
                str(path),
                "--account-column",
                "account",
                "--device-column",
                "device",
                "--merchant-column",
                "merchant",
                "--transaction-id-column",
                "transaction",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text(encoding="utf-8"))["report"]["node_count"] > 0
    assert main(["graph-analyze", str(path), "--account-column", "missing"]) == 0
    assert "missing" in capsys.readouterr().out
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps(
            DataSplit(
                train_indices=(0,),
                validation_indices=(1,),
                test_indices=(2,),
                strategy="chronological",
                row_count=3,
                target_column="label",
                target_task="classification",
                timestamp_column="timestamp",
            ).to_dict()
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "graph-features",
                str(path),
                "--timestamp-column",
                "timestamp",
                "--account-column",
                "account",
                "--split-manifest",
                str(split_path),
            ]
        )
        == 0
    )
    assert '"predictive_safe": true' in capsys.readouterr().out
    assert main(["graph-features", str(path), "--timestamp-column", "not_a_column"]) == 2
    original = path.read_bytes()
    assert main(["graph-build", str(path), "--output", str(path)]) == 2
    assert path.read_bytes() == original
