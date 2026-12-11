"""Agentic runner tests use generated in-memory data and mocked CrewAI boundaries."""

from dataclasses import replace

import pytest

from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.orchestration import (
    AgenticConfig,
    AnalysisPlan,
    InvestigationRequest,
    run_agentic_investigation,
    run_offline_investigation,
)
from fraudgraph.orchestration.agent_validation import ValidatedLeadSelection, ValidatedObservation
from fraudgraph.orchestration.agents import AgentReview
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
        investigation_id="agentic-test",
        requested_mode=mode,
    )


def _observation():
    return ValidatedObservation("data_quality", "quality.missing_values", ("ev-0000000000000025",))


def test_agentic_opt_in_is_required_and_does_not_import_crewai(monkeypatch):
    import fraudgraph.orchestration.agentic as agentic

    monkeypatch.setattr(
        agentic,
        "run_crewai_review",
        lambda *args, **kwargs: pytest.fail("CrewAI runner called without enabled=True"),
    )
    result = run_agentic_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=False),
    )
    assert result.review_status == "not_enabled"
    assert result.observations == ()
    assert result.report.final_state == "human_review_required"


def test_agentic_requires_agentic_request_mode():
    with pytest.raises(OrchestrationError, match="requested_mode='agentic'"):
        run_agentic_investigation(
            _request("offline"),
            AnalysisPlan(run_profile=True),
            agentic_config=AgenticConfig(enabled=False),
        )


def test_successful_mock_review_keeps_deterministic_metrics_and_findings(monkeypatch):
    import fraudgraph.orchestration.agentic as agentic

    observed = {}

    def fake_review(evidence, *, model, config):
        assert model == "openai/mock-model"
        observation = ValidatedObservation(
            "data_quality", "quality.missing_values", (evidence[0].evidence_id,)
        )
        selection = ValidatedLeadSelection(1, observation)
        observed["observation"] = observation
        observed["selection"] = selection
        return AgentReview((observation,), (selection,))

    monkeypatch.setattr(agentic, "run_crewai_review", fake_review)
    request = _request()
    plan = AnalysisPlan(run_profile=True)
    result = run_agentic_investigation(
        request,
        plan,
        agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    offline = run_offline_investigation(replace(request, requested_mode="offline"))

    assert result.review_status == "completed"
    assert result.report.findings == offline.findings
    assert result.report.evidence == offline.evidence
    assert result.report.row_count == offline.row_count
    observation = observed["observation"]
    selection = observed["selection"]
    assert result.lead_selections == (selection,)
    serialized = result.to_dict()
    assert serialized["final_state"] == "human_review_required"
    assert serialized["fraud_determination"] == "not_made"
    assert serialized["agent_review"]["observations"][0]["evidence_ids"] == [
        observation.evidence_ids[0]
    ]
    assert "missing_cell_ratio" not in str(serialized["agent_review"])


def test_missing_model_returns_deterministic_fallback(monkeypatch):
    import fraudgraph.orchestration.agentic as agentic

    monkeypatch.delenv("FRAUDGRAPH_AGENT_MODEL", raising=False)
    monkeypatch.setattr(
        agentic,
        "run_crewai_review",
        lambda *args, **kwargs: pytest.fail("CrewAI must not load without a model"),
    )
    result = run_agentic_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=True),
    )
    assert result.review_status == "fallback"
    assert "missing or invalid" in result.review_reason
    assert result.observations == ()
    assert result.lead_selections == ()


def test_invalid_model_identifier_falls_back_without_exposing_the_value(monkeypatch):
    import fraudgraph.orchestration.agentic as agentic

    monkeypatch.setattr(
        agentic,
        "run_crewai_review",
        lambda *args, **kwargs: pytest.fail("Invalid model identifier must not reach CrewAI"),
    )
    invalid_model = "provider/model\napi_key=private"
    result = run_agentic_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=True, model=invalid_model),
    )
    assert result.review_status == "fallback"
    assert "invalid" in result.review_reason
    assert invalid_model not in result.to_dict()["agent_review"]["reason"]


def test_missing_optional_crewai_import_falls_back_to_deterministic_report(monkeypatch):
    import fraudgraph.orchestration.agents as agents
    from fraudgraph.orchestration.errors import OrchestrationError

    monkeypatch.setattr(
        agents,
        "_load_optional_components",
        lambda: (_ for _ in ()).throw(OrchestrationError("optional CrewAI package unavailable")),
    )
    result = run_agentic_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    assert result.review_status == "fallback"
    assert result.observations == ()
    assert result.lead_selections == ()
    assert result.report.findings


@pytest.mark.parametrize("error", [ImportError("missing CrewAI"), TimeoutError("private key blah")])
def test_agent_failure_discards_entire_review(monkeypatch, error):
    import fraudgraph.orchestration.agentic as agentic

    partial = _observation()

    def fail_after_partial(*args, **kwargs):
        _ = partial
        raise error

    monkeypatch.setattr(agentic, "run_crewai_review", fail_after_partial)
    result = run_agentic_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    assert result.review_status == "fallback"
    assert result.observations == ()
    assert result.lead_selections == ()
    assert "private key" not in result.review_reason
    assert result.report.findings


def test_invalid_review_bundle_falls_back_atomically(monkeypatch):
    import fraudgraph.orchestration.agentic as agentic

    unknown = ValidatedObservation(
        "data_quality", "quality.missing_values", ("ev-ffffffffffffffff",)
    )
    monkeypatch.setattr(
        agentic,
        "run_crewai_review",
        lambda *args, **kwargs: AgentReview((unknown,), ()),
    )
    result = run_agentic_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    assert result.review_status == "fallback"
    assert result.observations == ()
    assert result.lead_selections == ()
