"""Causal feature and anomaly detector tests for Phase 6."""

import json
from dataclasses import asdict

import pytest

from fraudgraph.features import TransactionFeatureConfig, engineer_transaction_features
from fraudgraph.graph.features import append_engineered_features
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.preprocessing.schemas import DataSplit
from fraudgraph.temporal import (
    AnomalyConfig,
    AnomalyError,
    TemporalError,
    TemporalFeatureConfig,
    append_temporal_features,
    engineer_temporal_features,
    fit_anomaly_detector,
    score_anomaly_detector,
)
from main import main


def _dataset(rows: tuple[tuple[str | None, ...], ...]) -> TabularDataset:
    return TabularDataset(
        source_name="local-test.csv",
        columns=("account", "time", "amount", "merchant", "device", "value", "label"),
        rows=rows,
        size_bytes=0,
        file_format="csv",
    )


def _rows(count: int = 12) -> tuple[tuple[str, ...], ...]:
    return tuple(
        (
            "acct-a" if i % 2 == 0 else "acct-b",
            f"2025-01-{1 + (i // 24):02d}T{(i % 24):02d}:00:00Z",
            str(i + 1),
            "merchant-a" if i < 8 else "merchant-new",
            "device-a" if i < 7 else "device-new",
            str((i % 5) + 1),
            "yes" if i % 2 else "no",
        )
        for i in range(count)
    )


def _split(count: int = 12, strategy: str = "random") -> DataSplit:
    train = tuple(range(count // 2))
    validation = tuple(range(count // 2, count - 2))
    test = tuple(range(count - 2, count))
    return DataSplit(train, validation, test, strategy, count, "label", "classification")


def _config(**kwargs) -> TemporalFeatureConfig:
    values = {
        "timestamp_column": "time",
        "account_column": "account",
        "amount_column": "amount",
        "merchant_column": "merchant",
        "device_column": "device",
        "rolling_windows_hours": (1.0, 24.0),
    }
    values.update(kwargs)
    return TemporalFeatureConfig(**values)


def test_temporal_features_use_prior_events_and_preserve_row_order_and_source() -> None:
    dataset = _dataset(_rows())
    original = dataset.rows
    result = engineer_temporal_features(dataset, _config())
    values = [dict(record.values) for record in result.records]
    assert [record.row_index for record in result.records] == list(range(dataset.row_count))
    assert values[0]["temporal_prior_transaction_count"] == 0
    assert values[2]["temporal_prior_transaction_count"] == 1
    assert dataset.rows == original
    assert not result.metadata.predictive_safe
    json.dumps(result.to_dict(), allow_nan=False)


def test_equal_timestamps_do_not_contribute_to_one_another() -> None:
    rows = (
        ("acct-a", "2025-01-01T00:00:00Z", "10", "m", "d", "1", "no"),
        ("acct-a", "2025-01-01T00:00:00Z", "999", "new", "new", "2", "yes"),
        ("acct-a", "2025-01-01T01:00:00Z", "20", "m", "d", "3", "no"),
    )
    values = [
        dict(record.values)
        for record in engineer_temporal_features(_dataset(rows), _config()).records
    ]
    assert values[0]["temporal_prior_transaction_count"] == 0
    assert values[1]["temporal_prior_transaction_count"] == 0
    assert values[2]["temporal_prior_transaction_count"] == 2
    assert values[2]["temporal_prior_amount_mean"] == 504.5
    assert values[2]["temporal_amount_deviation_z"] is None


def test_rolling_window_boundaries_and_spending_change() -> None:
    rows = tuple(
        ("acct-a", f"2025-01-01T0{hour}:00:00Z", str(amount), "m", "d", "1", "no")
        for hour, amount in enumerate((10, 20, 30))
    )
    result = engineer_temporal_features(_dataset(rows), _config())
    values = dict(result.records[2].values)
    assert values["temporal_1h_count"] == 1
    assert values["temporal_1h_amount_sum"] == 20
    assert values["temporal_1h_amount_max"] == 20
    assert values["temporal_1h_frequency_change"] == 0
    assert values["temporal_1h_spending_change"] == 10


def test_future_data_does_not_change_earlier_features() -> None:
    before = _dataset(_rows(8))
    extended = _dataset(
        _rows(8) + (("acct-a", "2030-01-01T00:00:00Z", "999999", "m", "d", "1", "yes"),)
    )
    result_a = engineer_temporal_features(before, _config())
    result_b = engineer_temporal_features(extended, _config())
    assert result_a.records == result_b.records[:8]


def test_split_isolates_temporal_histories_and_chronological_boundary() -> None:
    dataset = _dataset(_rows())
    result = engineer_temporal_features(dataset, _config(), split=_split())
    values = [dict(record.values) for record in result.records]
    assert result.metadata.predictive_safe
    assert values[6]["temporal_prior_transaction_count"] == 0
    chronological_rows = tuple(
        (row[0], f"2025-01-{i + 1:02d}T00:00:00Z", *row[2:]) for i, row in enumerate(_rows())
    )
    chronological = _dataset(chronological_rows)
    causal_split = DataSplit(
        tuple(range(6)),
        tuple(range(6, 10)),
        (10, 11),
        "chronological",
        12,
        "label",
        "classification",
        "time",
    )
    safe = engineer_temporal_features(chronological, _config(), split=causal_split)
    assert dict(safe.records[6].values)["temporal_prior_transaction_count"] == 0
    broken = DataSplit(
        (6, 7, 8, 9, 10, 11),
        (0, 1, 2, 3),
        (4, 5),
        "chronological",
        12,
        "label",
        "classification",
        "time",
    )
    with pytest.raises(TemporalError, match="strictly after"):
        engineer_temporal_features(chronological, _config(), split=broken)


def test_missing_identifiers_and_missing_or_mixed_amounts_are_safe() -> None:
    rows = (
        (None, "2025-01-01T00:00:00Z", "bad", "m", "d", "1", "no"),
        ("acct-a", "2025-01-01T01:00:00Z", None, "m", "d", "2", "yes"),
    )
    result = engineer_temporal_features(_dataset(rows), _config())
    assert result.metadata.missing_identifier_rows == 1
    values = [dict(record.values) for record in result.records]
    assert values[0]["temporal_prior_amount_mean"] is None
    assert values[0]["temporal_prior_transaction_count"] is None
    assert values[1]["temporal_prior_amount_mean"] is None


def test_no_account_or_amount_columns_are_assumed() -> None:
    dataset = _dataset(_rows())
    result = engineer_temporal_features(
        dataset,
        TemporalFeatureConfig(timestamp_column="time", rolling_windows_hours=(24.0,)),
    )
    assert result.metadata.account_column is None
    assert "temporal_24h_amount_mean" not in result.metadata.generated_columns
    assert "temporal_24h_count" in result.metadata.generated_columns
    assert result.metadata.unavailable_features
    with pytest.raises(TemporalError, match="exploratory"):
        append_temporal_features(dataset, result)


def test_configured_columns_and_invalid_timestamps_have_clear_errors() -> None:
    with pytest.raises(TemporalError, match="missing"):
        engineer_temporal_features(_dataset(_rows()), _config(device_column="absent"))
    bad = _dataset((("a", "not-a-time", "1", "m", "d", "1", "no"),))
    with pytest.raises(TemporalError, match="invalid"):
        engineer_temporal_features(bad, _config())


@pytest.mark.parametrize("algorithm", ["isolation_forest", "lof", "statistical"])
def test_anomaly_detectors_fit_training_only_and_score_holdout(algorithm: str) -> None:
    rows = list(_rows())
    rows[-1] = ("acct-z", "2025-01-10T00:00:00Z", "100", "m", "d", "10000", "yes")
    dataset = _dataset(tuple(rows))
    split = _split()
    detector = fit_anomaly_detector(
        dataset, split, ("value", "amount"), algorithm, AnomalyConfig(random_state=5, n_neighbors=3)
    )
    report = score_anomaly_detector(
        detector, dataset, split, partition="test", account_column="account", hash_salt="local"
    )
    assert detector.training_row_count == len(split.train_indices)
    assert report.scored_row_count == len(split.test_indices)
    assert report.feature_columns == ("value", "amount")
    assert all(record.entity_id.startswith("acct_") for record in report.top_records)
    assert all("fraud" not in " ".join(record.evidence).lower() for record in report.top_records)
    json.dumps(report.to_dict(), allow_nan=False)


def test_target_exclusion_missing_numeric_imputation_and_train_only_medians() -> None:
    rows = list(_rows())
    rows[0] = (*rows[0][:5], "", rows[0][6])
    dataset = _dataset(tuple(rows))
    detector = fit_anomaly_detector(dataset, _split(), ("value",), "statistical")
    assert detector.medians == (3.0,)
    with pytest.raises(AnomalyError, match="target"):
        fit_anomaly_detector(dataset, _split(), ("label",), "isolation_forest")


def test_fitted_detector_scores_independent_unseen_rows_with_lof_novelty() -> None:
    training_data = _dataset(_rows())
    detector = fit_anomaly_detector(
        training_data,
        _split(),
        ("value", "amount"),
        "lof",
        AnomalyConfig(n_neighbors=3),
    )
    unseen_rows = (("acct-new", "2025-02-01T00:00:00Z", "500", "m-new", "d-new", "999", "yes"),)
    inference = _dataset(unseen_rows)
    report = score_anomaly_detector(detector, inference, partition="inference")
    assert report.scored_partition == "inference"
    assert report.scored_row_count == 1
    with pytest.raises(AnomalyError, match="inference"):
        score_anomaly_detector(detector, inference)


def test_constant_features_and_small_lof_training_fail_clearly() -> None:
    dataset = _dataset(tuple(("a", row[1], row[2], row[3], row[4], "1", row[6]) for row in _rows()))
    with pytest.raises(AnomalyError, match="constant"):
        fit_anomaly_detector(dataset, _split(), ("value",), "statistical")
    tiny = _dataset(_rows(6))
    split = DataSplit((0, 1), (2, 3), (4, 5), "random", 6, "label", "classification")
    with pytest.raises(AnomalyError, match="three training rows"):
        fit_anomaly_detector(tiny, split, ("value",), "lof")


def test_target_column_and_split_size_are_validated() -> None:
    dataset = _dataset(_rows())
    wrong_split = DataSplit(
        (0, 1, 2), (3,), tuple(range(4, 12)), "random", 12, "label", "classification"
    )
    with pytest.raises(AnomalyError, match="target"):
        fit_anomaly_detector(dataset, wrong_split, ("label",))
    with pytest.raises(AnomalyError, match="row_count"):
        fit_anomaly_detector(dataset, _split(10), ("value",))


def test_validation_and_test_rows_do_not_change_fitted_state() -> None:
    dataset = _dataset(_rows())
    changed_rows = list(_rows())
    for index in (10, 11):
        changed_rows[index] = (*changed_rows[index][:5], "99999999", changed_rows[index][6])
    changed = _dataset(tuple(changed_rows))
    left = fit_anomaly_detector(dataset, _split(), ("value",), "isolation_forest")
    right = fit_anomaly_detector(changed, _split(), ("value",), "isolation_forest")
    assert left.medians == right.medians
    assert left.robust_centers == right.robust_centers
    assert left.estimator is not None and right.estimator is not None
    assert left.estimator.offset_ == right.estimator.offset_


def test_temporal_cli_end_to_end_and_json_output(tmp_path, capsys) -> None:
    dataset = _dataset(_rows())
    csv_path = tmp_path / "local.csv"
    csv_path.write_text(
        ",".join(dataset.columns)
        + "\n"
        + "\n".join(",".join(value or "" for value in row) for row in dataset.rows),
        encoding="utf-8",
    )
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(asdict(_split())), encoding="utf-8")
    output_path = tmp_path / "temporal.json"
    assert (
        main(
            [
                "temporal-features",
                str(csv_path),
                "--timestamp-column",
                "time",
                "--account-column",
                "account",
                "--amount-column",
                "amount",
                "--split-manifest",
                str(split_path),
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    parsed = json.loads(output_path.read_text(encoding="utf-8"))
    assert parsed["metadata"]["predictive_safe"] is True

    assert (
        main(
            [
                "temporal-analyze",
                str(csv_path),
                "--timestamp-column",
                "time",
                "--account-column",
                "account",
                "--amount-column",
                "amount",
                "--split-manifest",
                str(split_path),
                "--features",
                "value",
                "--algorithm",
                "statistical",
                "--partition",
                "test",
            ]
        )
        == 0
    )
    response = json.loads(capsys.readouterr().out)
    assert response["anomaly_report"]["scored_partition"] == "test"
    assert response["temporal_feature_metadata"]["predictive_safe"] is True

    assert (
        main(
            [
                "detect-anomalies",
                str(csv_path),
                "--split-manifest",
                str(split_path),
                "--features",
                "value",
                "--algorithm",
                "isolation_forest",
                "--partition",
                "test",
            ]
        )
        == 0
    )
    detection = json.loads(capsys.readouterr().out)
    assert detection["algorithm"] == "isolation_forest"


def test_phase_two_and_graph_record_sets_can_be_combined_with_temporal_features() -> None:
    dataset = _dataset(_rows())
    phase2 = engineer_transaction_features(
        dataset,
        TransactionFeatureConfig(
            account_column="account", timestamp_column="time", amount_column="amount"
        ),
    )
    temporal = engineer_temporal_features(dataset, _config(), split=_split())
    graph_like_records = tuple(
        type("Record", (), {"row_index": index, "values": (("graph_prior_count", index),)})()
        for index in range(dataset.row_count)
    )
    combined = append_engineered_features(
        dataset, phase2.records, temporal.records, graph_like_records
    )
    assert combined.row_count == dataset.row_count
    assert "temporal_prior_transaction_count" in combined.columns
    assert "graph_prior_count" in combined.columns
