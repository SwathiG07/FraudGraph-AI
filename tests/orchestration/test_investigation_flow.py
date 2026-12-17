"""CrewAI Flow execution tests; CrewAI helpers are mocked to avoid provider calls."""

import json
import traceback

import pytest

from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.orchestration import (
    AgenticConfig,
    AnalysisPlan,
    InvestigationRequest,
    flow_runner,
    run_flow_investigation,
)
from fraudgraph.orchestration.agent_validation import (
    validate_agent_output,
    validate_lead_output,
)
from fraudgraph.orchestration.collection import EvidenceCollectionResult
from fraudgraph.orchestration.errors import EvidenceValidationError
from fraudgraph.orchestration.schemas import Evidence, EvidenceProvenance


@pytest.fixture
def flow_module():
    pytest.importorskip("crewai")
    pytest.importorskip("pydantic")
    from fraudgraph.orchestration import investigation_flow

    return investigation_flow


def _request():
    dataset = TabularDataset(
        "synthetic.csv",
        ("account_id", "amount", "label"),
        (
            ("account-secret-933", "3", "0"),
            ("account-secret-122", None, "1"),
            ("account-secret-534", "8", "0"),
            ("account-secret-017", "10", "1"),
            ("account-secret-892", "5", "0"),
            ("account-secret-117", "12", "1"),
        ),
        256,
        "csv",
    )
    return InvestigationRequest(
        dataset,
        target_column="label",
        investigation_id="actual-flow-smoke",
        requested_mode="agentic",
    )


def _agentic_config():
    return AgenticConfig(enabled=True, model="openai/mock-model")


def _evidence(evidence_id, kind, phase, api, summary):
    return Evidence(
        evidence_id,
        kind,
        tuple(sorted(summary.items())),
        EvidenceProvenance(phase, api, "deterministic", "direct_input"),
    )


def test_actual_flow_runs_lifecycle_once_in_order_and_keeps_state_safe(monkeypatch, flow_module):
    request = _request()
    calls = []
    counters = {"collect": 0, "assemble": 0}
    saved = {}
    collect = flow_runner.collect_evidence
    assemble = flow_runner.assemble_report
    flow_class = flow_module.InvestigationFlow
    model_evidence = _evidence(
        "ev-0000000000000023",
        "model_diagnostics",
        "4",
        "fraudgraph.explainability.diagnose_partition",
        {"false_positive_count": 1, "false_negative_count": 0},
    )
    temporal_evidence = _evidence(
        "ev-0000000000000022",
        "anomaly_summary",
        "6",
        "fraudgraph.temporal.score_anomaly_detector",
        {"algorithm": "statistical", "anomaly_count": 2, "scored_row_count": 6},
    )

    def count_collect(*args, **kwargs):
        counters["collect"] += 1
        collected = collect(*args, **kwargs)
        return EvidenceCollectionResult(
            (*collected.evidence, temporal_evidence, model_evidence), collected.statuses
        )

    def count_assemble(*args, **kwargs):
        counters["assemble"] += 1
        return assemble(*args, **kwargs)

    def specialist(agent, evidence, *, model, config):
        calls.append(("specialist", agent))
        assert model == "openai/mock-model"
        evidence_by_kind = {item.kind: item for item in evidence}
        code, kind = {
            "data_quality": ("quality.missing_values", "dataset_profile"),
            "model_evaluation": ("model.false_positives", "model_diagnostics"),
            "network_temporal": ("temporal.anomaly_signal", "anomaly_summary"),
        }[agent]
        return validate_agent_output(
            agent,
            {
                "observations": [
                    {"code": code, "evidence_ids": [evidence_by_kind[kind].evidence_id]}
                ]
            },
            evidence,
        )

    def lead(observations, evidence, *, model, config):
        calls.append(("lead", tuple(item.agent for item in observations)))
        assert tuple(item.agent for item in observations) == (
            "data_quality",
            "model_evaluation",
            "network_temporal",
        )
        return validate_lead_output(
            {
                "selections": [
                    {
                        "agent": item.agent,
                        "code": item.code,
                        "evidence_ids": list(item.evidence_ids),
                    }
                    for item in observations
                ]
            },
            observations,
        )

    kickoff = flow_class.kickoff

    def capture_kickoff(self, *args, **kwargs):
        try:
            output = kickoff(self, *args, **kwargs)
        except Exception:
            saved["kickoff_error"] = traceback.format_exc()
            raise
        saved["output"] = output
        saved["state"] = self.state.model_dump(mode="json")
        saved["context"] = self._runtime_context
        return output

    monkeypatch.setattr(flow_runner, "collect_evidence", count_collect)
    monkeypatch.setattr(flow_runner, "assemble_report", count_assemble)
    monkeypatch.setattr(flow_class, "kickoff", capture_kickoff)
    monkeypatch.setattr(flow_module, "run_specialist_review", specialist)
    monkeypatch.setattr(flow_module, "run_lead_review", lead)

    result = run_flow_investigation(
        request,
        AnalysisPlan(run_profile=True),
        agentic_config=_agentic_config(),
    )

    assert counters == {"collect": 1, "assemble": 1}
    assert calls == [
        ("specialist", "data_quality"),
        ("specialist", "model_evaluation"),
        ("specialist", "network_temporal"),
        ("lead", ("data_quality", "model_evaluation", "network_temporal")),
    ], (
        f"Flow review did not complete: {saved.get('kickoff_error')!r}; "
        f"state={saved.get('state')!r}; "
        f"review_status={getattr(saved.get('context'), 'review_status', None)!r}; "
        f"eligible={getattr(saved.get('context'), 'eligible', None)!r}"
    )
    assert result.review_status == "completed"
    assert len(result.observations) == 3
    assert len(result.lead_selections) == 3
    assert result.report.final_state == "human_review_required"
    state_text = json.dumps(saved["state"], sort_keys=True)
    output_text = repr(saved["output"])
    for sensitive in (
        "account-secret-933",
        "account_id",
        "synthetic.csv",
        "ev-",
        "missing_cell_ratio",
    ):
        assert sensitive not in state_text
        assert sensitive not in output_text
    assert saved["context"].request.dataset is request.dataset
    assert saved["state"]["completed_specialists"] == [
        "data_quality",
        "model_evaluation",
        "network_temporal",
    ]
    assert saved["state"]["observation_count"] == 3
    assert saved["state"]["lead_selection_count"] == 3


@pytest.mark.parametrize("failure", ["specialist", "lead", "router"])
def test_flow_stage_failures_return_atomic_fallback(monkeypatch, flow_module, failure):
    calls = []

    def specialist(agent, evidence, *, model, config):
        calls.append("specialist")
        if failure == "specialist" and agent == "network_temporal":
            raise EvidenceValidationError("invalid specialist output")
        profile = next(item for item in evidence if item.kind == "dataset_profile")
        return validate_agent_output(
            agent,
            {
                "observations": [
                    {"code": "quality.missing_values", "evidence_ids": [profile.evidence_id]}
                ]
            },
            evidence,
        )

    def lead(observations, evidence, *, model, config):
        calls.append("lead")
        if failure == "lead":
            raise EvidenceValidationError("invalid lead selections")
        return ()

    monkeypatch.setattr(flow_module, "run_specialist_review", specialist)
    monkeypatch.setattr(flow_module, "run_lead_review", lead)
    if failure == "specialist":
        monkeypatch.setattr(
            flow_runner,
            "eligible_specialists",
            lambda _evidence: ("data_quality", "network_temporal"),
        )
    if failure == "router":
        monkeypatch.setattr(
            flow_module,
            "_has_observations",
            lambda _context: (_ for _ in ()).throw(RuntimeError("router failure")),
        )

    result = run_flow_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=_agentic_config(),
    )

    assert result.review_status == "fallback"
    assert result.observations == ()
    assert result.lead_selections == ()
    assert result.report.evidence
    if failure == "specialist":
        assert calls == ["specialist", "specialist"]
    elif failure == "router":
        assert calls == ["specialist"]
    else:
        assert calls == ["specialist", "lead"]


def test_flow_routes_empty_specialist_output_without_running_lead(monkeypatch, flow_module):
    calls = []

    def specialist(agent, evidence, *, model, config):
        calls.append("specialist")
        return ()

    monkeypatch.setattr(flow_module, "run_specialist_review", specialist)
    monkeypatch.setattr(
        flow_module,
        "run_lead_review",
        lambda *_args, **_kwargs: pytest.fail("lead must not run without observations"),
    )

    result = run_flow_investigation(
        _request(),
        AnalysisPlan(run_profile=True),
        agentic_config=_agentic_config(),
    )

    assert calls == ["specialist"]
    assert result.review_status == "no_applicable_evidence"
    assert result.observations == ()
    assert result.lead_selections == ()
