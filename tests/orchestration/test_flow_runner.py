"""Public Flow runner tests that do not require CrewAI or Pydantic."""

import pytest

from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.orchestration import (
    AgenticConfig,
    AnalysisPlan,
    InvestigationRequest,
    flow_runner,
    run_flow_investigation,
)
from fraudgraph.orchestration.errors import OrchestrationError


def _request(mode="agentic"):
    dataset = TabularDataset(
        "synthetic.csv",
        ("amount", "label"),
        (("3", "0"), (None, "1"), ("8", "0"), ("10", "1"), ("5", "0"), ("12", "1")),
        128,
        "csv",
    )
    return InvestigationRequest(
        dataset,
        target_column="label",
        investigation_id="flow-runner-test",
        requested_mode=mode,
    )


def test_disabled_flow_collects_and_assembles_once_without_optional_import(monkeypatch):
    calls = {"collect": 0, "assemble": 0}
    collect = flow_runner.collect_evidence
    assemble = flow_runner.assemble_report

    def count_collect(*args, **kwargs):
        calls["collect"] += 1
        return collect(*args, **kwargs)

    def count_assemble(*args, **kwargs):
        calls["assemble"] += 1
        return assemble(*args, **kwargs)

    monkeypatch.setattr(flow_runner, "collect_evidence", count_collect)
    monkeypatch.setattr(flow_runner, "assemble_report", count_assemble)
    monkeypatch.setattr(
        flow_runner,
        "_execute_flow",
        lambda *_: pytest.fail("disabled review must not import or execute the Flow"),
    )

    result = run_flow_investigation(
        _request(), AnalysisPlan(run_profile=True), agentic_config=AgenticConfig(enabled=False)
    )

    assert calls == {"collect": 1, "assemble": 1}
    assert result.review_status == "not_enabled"
    assert result.observations == ()
    assert result.lead_selections == ()
    assert result.report.final_state == "human_review_required"


def test_no_eligible_specialist_does_not_import_flow(monkeypatch):
    monkeypatch.setattr(
        flow_runner,
        "_execute_flow",
        lambda *_: pytest.fail("Flow must not load when no specialist is eligible"),
    )

    result = run_flow_investigation(
        _request(),
        AnalysisPlan(),
        agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )

    assert result.review_status == "no_applicable_evidence"
    assert result.report.evidence == ()


def test_post_baseline_failure_returns_atomic_deterministic_fallback(monkeypatch):
    calls = {"collect": 0, "assemble": 0}
    collect = flow_runner.collect_evidence
    assemble = flow_runner.assemble_report
    baseline = {}

    def count_collect(*args, **kwargs):
        calls["collect"] += 1
        return collect(*args, **kwargs)

    def count_assemble(*args, **kwargs):
        calls["assemble"] += 1
        baseline["report"] = assemble(*args, **kwargs)
        return baseline["report"]

    def fail_flow(_runtime):
        raise RuntimeError("private data must not escape")

    monkeypatch.setattr(flow_runner, "collect_evidence", count_collect)
    monkeypatch.setattr(flow_runner, "assemble_report", count_assemble)
    monkeypatch.setattr(flow_runner, "_execute_flow", fail_flow)

    result = run_flow_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )

    assert calls == {"collect": 1, "assemble": 1}
    assert result.review_status == "fallback"
    assert result.observations == ()
    assert result.lead_selections == ()
    assert result.report.evidence == baseline["report"].evidence
    assert result.report.findings == baseline["report"].findings
    assert "private data" not in result.review_reason


def test_pre_baseline_failure_is_project_error_and_is_not_retried(monkeypatch):
    calls = 0

    def fail_collect(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("private dataset details")

    monkeypatch.setattr(flow_runner, "collect_evidence", fail_collect)
    with pytest.raises(OrchestrationError, match="baseline could not be created"):
        run_flow_investigation(
            _request(),
            AnalysisPlan(run_profile=True),
            agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
        )
    assert calls == 1


def test_explicit_flow_request_validation_happens_before_collection(monkeypatch):
    monkeypatch.setattr(
        flow_runner,
        "collect_evidence",
        lambda *_args, **_kwargs: pytest.fail("invalid request must fail before collection"),
    )
    with pytest.raises(OrchestrationError, match="requested_mode='agentic'"):
        run_flow_investigation(
            _request("offline"),
            AnalysisPlan(run_profile=True),
            agentic_config=AgenticConfig(enabled=False),
        )
