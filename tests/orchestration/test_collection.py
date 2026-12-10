"""Deterministic collector tests use small, generated datasets only."""

import pytest

import fraudgraph.orchestration.collection as collection_module
from fraudgraph.automl import AutoMLConfig
from fraudgraph.graph import GraphConfig
from fraudgraph.ingestion import profile_dataset
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.orchestration import (
    AnalysisPlan,
    EvidenceCollectionResult,
    InvestigationConfig,
    InvestigationRequest,
    OrchestrationError,
    collect_evidence,
)
from fraudgraph.orchestration.adapters import adapt_phase_result
from fraudgraph.preprocessing import SplitConfig
from fraudgraph.temporal import TemporalFeatureConfig


def _dataset(*, invalid_timestamps: bool = False) -> TabularDataset:
    rows = []
    for index in range(60):
        stamp = (
            "not-a-date"
            if invalid_timestamps
            else f"2025-01-{index // 24 + 1:02d}T{index % 24:02d}:00:00"
        )
        rows.append(
            (
                f"acct-{index % 6:03d}",
                f"device-{index % 8:03d}",
                f"merchant-{index % 4:03d}",
                f"tx-{index:04d}",
                stamp,
                str(10 + (index * 7) % 31),
                "fraud" if index % 2 else "legitimate",
            )
        )
    return TabularDataset(
        "generated.csv",
        (
            "account_id",
            "device_id",
            "merchant_id",
            "transaction_id",
            "created_at",
            "amount",
            "label",
        ),
        tuple(rows),
        10_000,
        "csv",
    )


def _plan(**kwargs) -> AnalysisPlan:
    return AnalysisPlan(**kwargs)


def _status(result: EvidenceCollectionResult, name: str):
    return next(item for item in result.statuses if item.analysis == name)


def test_analysis_plan_validates_flags_dependencies_and_explicit_selections():
    with pytest.raises(OrchestrationError, match="boolean"):
        AnalysisPlan(run_profile=1)
    with pytest.raises(OrchestrationError, match="run_preprocessing"):
        AnalysisPlan(run_automl=True)
    with pytest.raises(OrchestrationError, match="run_automl"):
        AnalysisPlan(run_diagnostics=True, run_preprocessing=True)
    with pytest.raises(OrchestrationError, match="explicitly selected"):
        AnalysisPlan(run_anomaly_detection=True, run_splitting=True)
    with pytest.raises(OrchestrationError, match="GraphConfig"):
        AnalysisPlan(run_static_graph=True)
    with pytest.raises(OrchestrationError, match="timestamp_column"):
        AnalysisPlan(
            run_historical_graph_features=True,
            run_preprocessing=True,
            graph_config=GraphConfig(account_column="account_id"),
        )
    with pytest.raises(OrchestrationError, match="TemporalFeatureConfig"):
        AnalysisPlan(run_temporal_features=True, run_preprocessing=True)


def test_each_operation_defaults_to_not_requested_and_profile_is_explicit():
    dataset = _dataset()
    request = InvestigationRequest(dataset, investigation_id="profile-case")
    empty = collect_evidence(request, AnalysisPlan())
    assert not empty.evidence
    assert all(status.status == "not_requested" for status in empty.statuses)

    result = collect_evidence(request, AnalysisPlan(run_profile=True))
    assert [item.kind for item in result.evidence] == ["dataset_profile"]
    assert _status(result, "profile").status == "completed"
    assert result.evidence[0].provenance.dataset_association == "direct_input"
    assert _status(result, "automl").status == "not_requested"
    assert "acct-000" not in str(result.to_dict())


def test_collector_runs_phase_apis_and_reuses_one_prepared_dataset(monkeypatch):
    dataset = _dataset()
    original_rows = dataset.rows
    request = InvestigationRequest(dataset, target_column="label", investigation_id="all-phases")
    original_prepare = collection_module.prepare_dataset
    calls = 0

    def counted_prepare(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(collection_module, "prepare_dataset", counted_prepare)
    plan = AnalysisPlan(
        run_profile=True,
        run_preprocessing=True,
        run_automl=True,
        run_diagnostics=True,
        run_permutation_importance=True,
        run_static_graph=True,
        run_historical_graph_features=True,
        run_temporal_features=True,
        run_anomaly_detection=True,
        split_config=SplitConfig(
            strategy="stratified",
            train_fraction=0.6,
            validation_fraction=0.2,
            test_fraction=0.2,
        ),
        automl_config=AutoMLConfig(
            candidate_models=("logistic_regression",), logistic_max_iter=100
        ),
        graph_config=GraphConfig(
            account_column="account_id",
            device_column="device_id",
            merchant_column="merchant_id",
            transaction_id_column="transaction_id",
            timestamp_column="created_at",
        ),
        temporal_config=TemporalFeatureConfig(
            timestamp_column="created_at",
            account_column="account_id",
            amount_column="amount",
            merchant_column="merchant_id",
            device_column="device_id",
        ),
        anomaly_features=("amount",),
        anomaly_algorithm="statistical",
    )

    result = collect_evidence(request, plan)

    assert calls == 1
    assert all(status.status == "completed" for status in result.statuses)
    assert {item.provenance.phase for item in result.evidence} == {"1", "2", "3", "4", "5", "6"}
    assert all(item.provenance.dataset_association == "direct_input" for item in result.evidence)
    serialized = str(result.to_dict())
    assert "acct-000" not in serialized
    assert "device-000" not in serialized
    assert "tx-0000" not in serialized
    assert "legitimate" not in serialized
    assert dataset.rows == original_rows


def test_unavailable_target_skips_selected_split_dependent_analyses():
    request = InvestigationRequest(_dataset(), investigation_id="no-target")
    plan = AnalysisPlan(
        run_preprocessing=True,
        run_automl=True,
        run_anomaly_detection=True,
        anomaly_features=("amount",),
    )

    result = collect_evidence(request, plan)

    assert _status(result, "preprocessing").status == "skipped"
    assert "No target_column" in _status(result, "preprocessing").reason
    assert _status(result, "automl").status == "skipped"
    assert _status(result, "anomaly_detection").status == "skipped"
    assert not result.evidence


def test_missing_graph_mappings_are_reported_as_skipped_and_static_graph_needs_no_target():
    request = InvestigationRequest(_dataset(), investigation_id="no-graph-map")
    plan = AnalysisPlan(run_static_graph=True, graph_config=GraphConfig())

    result = collect_evidence(request, plan)

    status = _status(result, "static_graph")
    assert status.status == "skipped"
    assert "mapping" in status.reason
    assert _status(result, "preprocessing").status == "not_requested"


def test_static_graph_runs_with_explicit_mapping_without_supervised_target():
    dataset = _dataset()
    result = collect_evidence(
        InvestigationRequest(dataset, investigation_id="graph-no-target"),
        AnalysisPlan(
            run_static_graph=True,
            graph_config=GraphConfig(
                account_column="account_id",
                device_column="device_id",
                merchant_column="merchant_id",
                transaction_id_column="transaction_id",
            ),
        ),
    )
    assert _status(result, "static_graph").status == "completed"
    assert _status(result, "preprocessing").status == "not_requested"
    assert result.evidence[0].provenance.phase == "5"


def test_standalone_split_is_reused_for_anomaly_without_fitting_preprocessor():
    dataset = _dataset()
    result = collect_evidence(
        InvestigationRequest(dataset, target_column="label", investigation_id="split-anomaly"),
        AnalysisPlan(
            run_splitting=True,
            run_anomaly_detection=True,
            split_config=SplitConfig(
                strategy="stratified",
                train_fraction=0.6,
                validation_fraction=0.2,
                test_fraction=0.2,
            ),
            anomaly_features=("amount",),
            anomaly_algorithm="statistical",
        ),
    )
    assert _status(result, "splitting").status == "completed"
    assert _status(result, "preprocessing").status == "not_requested"
    assert _status(result, "anomaly_detection").status == "completed"
    assert {item.kind for item in result.evidence} == {"data_split", "anomaly_summary"}


def test_invalid_timestamps_fail_temporal_operation_with_safe_reason():
    request = InvestigationRequest(_dataset(invalid_timestamps=True), investigation_id="bad-time")
    plan = AnalysisPlan(
        run_temporal_features=True,
        temporal_config=TemporalFeatureConfig(
            timestamp_column="created_at", account_column="account_id"
        ),
        allow_unpartitioned_features=True,
    )

    result = collect_evidence(request, plan)

    status = _status(result, "temporal_features")
    assert status.status == "failed"
    assert "timestamp" in status.reason.lower()
    assert "not-a-date" not in str(result.to_dict())


def test_failed_chronological_split_is_reported_and_dependent_work_is_not_run():
    request = InvestigationRequest(
        _dataset(invalid_timestamps=True),
        target_column="label",
        investigation_id="bad-split",
    )
    plan = AnalysisPlan(
        run_preprocessing=True,
        run_automl=True,
        split_config=SplitConfig(strategy="chronological", timestamp_column="created_at"),
    )

    result = collect_evidence(request, plan)

    assert _status(result, "preprocessing").status == "failed"
    assert "Phase 2" in _status(result, "preprocessing").reason
    assert _status(result, "automl").status == "skipped"
    assert not any(item.kind == "model_evaluation" for item in result.evidence)


def test_historical_features_require_a_split_unless_explicitly_exploratory():
    graph_config = GraphConfig(
        account_column="account_id",
        timestamp_column="created_at",
    )
    with pytest.raises(OrchestrationError, match="allow_unpartitioned_features"):
        AnalysisPlan(
            run_historical_graph_features=True,
            graph_config=graph_config,
        )

    result = collect_evidence(
        InvestigationRequest(_dataset(), investigation_id="exploratory"),
        AnalysisPlan(
            run_historical_graph_features=True,
            graph_config=graph_config,
            allow_unpartitioned_features=True,
        ),
    )
    assert _status(result, "historical_graph_features").status == "completed"
    assert dict(result.evidence[0].summary)["predictive_safe"] is False


def test_selected_static_graph_resource_failure_is_not_silently_skipped():
    request = InvestigationRequest(_dataset(), investigation_id="graph-limit")
    plan = AnalysisPlan(
        run_static_graph=True,
        graph_config=GraphConfig(account_column="account_id", max_rows=10),
    )

    result = collect_evidence(request, plan)

    status = _status(result, "static_graph")
    assert status.status == "failed"
    assert "resource limits" in status.reason


def test_caller_supplied_results_remain_unverified_while_collector_results_are_direct():
    dataset = _dataset()
    external_profile = profile_dataset(dataset)
    supplied = adapt_phase_result(external_profile, dataset, "provenance-case")
    collected = collect_evidence(
        InvestigationRequest(dataset, investigation_id="provenance-case"),
        AnalysisPlan(run_profile=True),
    )

    assert supplied.provenance.dataset_association == "caller_supplied_unverified"
    assert collected.evidence[0].provenance.dataset_association == "direct_input"
    assert dict(supplied.summary).get("dataset_association") is None


def test_status_result_validation_and_no_crewai_imports():
    import sys

    assert "crewai" not in sys.modules
    result = collect_evidence(
        InvestigationRequest(_dataset(), investigation_id="result-schema"),
        AnalysisPlan(run_profile=True),
        config=InvestigationConfig(include_column_summaries=False),
    )
    serialized = result.to_dict()
    assert serialized["analyses"][0] == {
        "analysis": "profile",
        "status": "completed",
        "reason": None,
    }
    assert "transaction_id" not in str(serialized)
