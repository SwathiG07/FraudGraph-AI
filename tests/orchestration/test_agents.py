"""Crew construction tests use fake CrewAI objects and synthetic evidence only."""

from types import SimpleNamespace

import pytest

from fraudgraph.orchestration import agents
from fraudgraph.orchestration.config import AgenticConfig
from fraudgraph.orchestration.errors import EvidenceValidationError
from fraudgraph.orchestration.schemas import Evidence, EvidenceProvenance


def _evidence(evidence_id, kind, phase, api, summary):
    return Evidence(
        evidence_id,
        kind,
        tuple(sorted(summary.items())),
        EvidenceProvenance(phase, api, "deterministic", "direct_input"),
    )


def _fixtures():
    return (
        _evidence(
            "ev-0000000000000021",
            "dataset_profile",
            "1",
            "fraudgraph.ingestion.profile_dataset",
            {
                "missing_cell_ratio": 0.1,
                "duplicate_row_count": 0,
                "constant_column_count": 0,
                "outlier_column_count": 0,
                "detected_leakage_issue_count": 0,
                "heuristic_leakage_warning_count": 0,
                "target": None,
            },
        ),
        _evidence(
            "ev-0000000000000022",
            "anomaly_summary",
            "6",
            "fraudgraph.temporal.score_anomaly_detector",
            {"anomaly_count": 2},
        ),
        _evidence(
            "ev-0000000000000023",
            "model_diagnostics",
            "4",
            "fraudgraph.explainability.diagnose_partition",
            {"false_positive_count": 1, "false_negative_count": 0},
        ),
    )


class _FakePrivateAttribute:
    def __set_name__(self, owner, name):
        self.storage_name = f"__private_{name}"

    def __get__(self, instance, owner):
        if instance is None:
            return self
        return instance.__dict__[self.storage_name]

    def __set__(self, instance, value):
        instance.__dict__[self.storage_name] = value


class _FakeBaseTool:
    def __init__(self):
        pass


class _FakeAgent:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.instances.append(self)


class _FakeTask:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.instances.append(self)


class _FakeCrew:
    instances = []
    response_queue = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.instances.append(self)

    def kickoff(self):
        payload = self.response_queue.pop(0)
        return SimpleNamespace(tasks_output=[SimpleNamespace(pydantic=payload)])


class _FakeProcess:
    sequential = object()


def _install_fake_components(monkeypatch, responses):
    _FakeAgent.instances.clear()
    _FakeTask.instances.clear()
    _FakeCrew.instances.clear()
    _FakeCrew.response_queue = list(responses)
    monkeypatch.setattr(
        agents,
        "_load_optional_components",
        lambda: SimpleNamespace(
            Agent=_FakeAgent,
            Task=_FakeTask,
            Crew=_FakeCrew,
            Process=_FakeProcess,
            BaseTool=_FakeBaseTool,
            PrivateAttr=_FakePrivateAttribute,
            EvidenceLookupPayload=object,
            SpecialistReviewPayload=object,
            LeadReviewPayload=object,
        ),
    )


def test_specialists_are_scoped_and_lead_receives_only_validated_observations(monkeypatch):
    evidence = _fixtures()
    data_observation = {
        "code": "quality.missing_values",
        "evidence_ids": ["ev-0000000000000021"],
    }
    model_observation = {
        "code": "model.false_positives",
        "evidence_ids": ["ev-0000000000000023"],
    }
    network_observation = {
        "code": "temporal.anomaly_signal",
        "evidence_ids": ["ev-0000000000000022"],
    }
    _install_fake_components(
        monkeypatch,
        [
            {"observations": [data_observation]},
            {"observations": [model_observation]},
            {"observations": [network_observation]},
            {
                "selections": [
                    {
                        "agent": "network_temporal",
                        **network_observation,
                    },
                    {"agent": "data_quality", **data_observation},
                ]
            },
        ],
    )

    review = agents.run_crewai_review(
        evidence,
        model="openai/mock-model",
        config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )

    assert [item.agent for item in review.observations] == [
        "data_quality",
        "model_evaluation",
        "network_temporal",
    ]
    assert [item.kwargs["role"] for item in _FakeAgent.instances] == [
        "Data Quality Reviewer",
        "Model Evaluation Reviewer",
        "Network and Temporal Reviewer",
        "Lead Investigator",
    ]
    assert [item.priority for item in review.lead_selections] == [1, 2]
    assert len(_FakeCrew.instances) == 4
    assert all(item.kwargs["process"] is _FakeProcess.sequential for item in _FakeCrew.instances)
    assert all(item.kwargs["memory"] is False for item in _FakeCrew.instances)
    for agent in _FakeAgent.instances[:3]:
        assert agent.kwargs["allow_delegation"] is False
        assert agent.kwargs["memory"] is False
        assert agent.kwargs["allow_code_execution"] is False
        assert len(agent.kwargs["tools"]) == 1
    lead = _FakeAgent.instances[-1]
    assert lead.kwargs["tools"] == []
    lead_context = _FakeTask.instances[-1].kwargs["description"]
    assert "Validated specialist observations" in lead_context
    assert "accuracy" not in lead_context
    assert _FakeCrew.instances[-1].kwargs["agents"] == [lead]

    data_tool = _FakeAgent.instances[0].kwargs["tools"][0]
    assert type(data_tool).__annotations__["name"] == "str"
    assert type(data_tool).__annotations__["description"] == "str"
    assert type(data_tool).__annotations__["args_schema"] == "type"
    assert '"kind":"dataset_profile"' in data_tool._run("ev-0000000000000021")
    with pytest.raises(EvidenceValidationError, match="outside this agent's scope"):
        data_tool._run("ev-0000000000000022")

    scoped_ids = {
        "model_evaluation": ("ev-0000000000000023", "ev-0000000000000021"),
        "network_temporal": ("ev-0000000000000022", "ev-0000000000000023"),
    }
    for index, (allowed_id, denied_id) in enumerate(scoped_ids.values(), start=1):
        tool = _FakeAgent.instances[index].kwargs["tools"][0]
        assert allowed_id in tool._run(allowed_id)
        with pytest.raises(EvidenceValidationError, match="outside this agent's scope"):
            tool._run(denied_id)


def test_specialist_and_lead_helpers_are_independently_reusable(monkeypatch):
    evidence = _fixtures()
    specialist_payload = {
        "observations": [
            {
                "code": "quality.missing_values",
                "evidence_ids": ["ev-0000000000000021"],
            }
        ]
    }
    _install_fake_components(
        monkeypatch,
        [
            specialist_payload,
            {
                "selections": [
                    {
                        "agent": "data_quality",
                        **specialist_payload["observations"][0],
                    }
                ]
            },
        ],
    )

    observations = agents.run_specialist_review(
        "data_quality",
        evidence,
        model="openai/mock-model",
        config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    assert len(observations) == 1
    assert observations[0].agent == "data_quality"
    assert len(_FakeCrew.instances) == 1

    selections = agents.run_lead_review(
        observations,
        evidence,
        model="openai/mock-model",
        config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    assert len(selections) == 1
    assert selections[0].observation == observations[0]
    assert len(_FakeCrew.instances) == 2
    lead_prompt = _FakeTask.instances[-1].kwargs["description"]
    assert '"agent":"data_quality"' in lead_prompt
    assert "missing_cell_ratio" not in lead_prompt


def test_lead_helper_rejects_unvalidated_or_out_of_evidence_observations(monkeypatch):
    evidence = _fixtures()
    _install_fake_components(monkeypatch, [])
    forged = (
        agents.ValidatedObservation(
            "data_quality", "quality.missing_values", ("ev-ffffffffffffffff",)
        ),
    )
    with pytest.raises(EvidenceValidationError):
        agents.run_lead_review(
            forged,
            evidence,
            model="openai/mock-model",
            config=AgenticConfig(enabled=True, model="openai/mock-model"),
        )
    assert _FakeCrew.instances == []


def test_invalid_lead_selection_triggers_existing_atomic_fallback(monkeypatch):
    from fraudgraph.ingestion.schemas import TabularDataset
    from fraudgraph.orchestration import (
        AnalysisPlan,
        InvestigationRequest,
        run_agentic_investigation,
        run_offline_investigation,
    )

    dataset = TabularDataset(
        "synthetic.csv",
        ("amount", "label"),
        (("3", "0"), (None, "1"), ("8", "0"), ("10", "1"), ("5", "0"), ("12", "1")),
        128,
        "csv",
    )
    request = InvestigationRequest(
        dataset,
        target_column="label",
        investigation_id="helper-atomic-fallback",
        requested_mode="offline",
    )
    baseline = run_offline_investigation(request)
    profile_id = next(
        item.evidence_id for item in baseline.evidence if item.kind == "dataset_profile"
    )
    _install_fake_components(
        monkeypatch,
        [
            {"observations": [{"code": "quality.missing_values", "evidence_ids": [profile_id]}]},
            {
                "selections": [
                    {
                        "agent": "model_evaluation",
                        "code": "model.false_positives",
                        "evidence_ids": [profile_id],
                    }
                ]
            },
        ],
    )

    from dataclasses import replace

    result = run_agentic_investigation(
        replace(request, requested_mode="agentic"),
        AnalysisPlan(run_profile=True),
        agentic_config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    assert result.review_status == "fallback"
    assert result.observations == ()
    assert result.lead_selections == ()
    assert result.report.evidence == baseline.evidence
    assert result.report.findings == baseline.findings
    assert len(_FakeCrew.instances) == 2


def test_no_supported_evidence_does_not_load_crewai(monkeypatch):
    split_only = _evidence(
        "ev-0000000000000024",
        "data_split",
        "2",
        "fraudgraph.preprocessing.split_dataset",
        {"strategy": "stratified", "row_count": 20},
    )
    monkeypatch.setattr(
        agents,
        "_load_optional_components",
        lambda: pytest.fail("CrewAI should not load without evidence supporting a review code"),
    )
    review = agents.run_crewai_review(
        (split_only,),
        model="openai/mock-model",
        config=AgenticConfig(enabled=True, model="openai/mock-model"),
    )
    assert review.observations == ()
    assert review.lead_selections == ()


def test_eligible_specialists_preserve_fixed_order_and_evidence_scope():
    assert agents.eligible_specialists(_fixtures()) == (
        "data_quality",
        "model_evaluation",
        "network_temporal",
    )


def test_invalid_specialist_output_stops_before_lead(monkeypatch):
    evidence = _fixtures()
    _install_fake_components(
        monkeypatch,
        [{"observations": [{"code": "invented.code", "evidence_ids": ["ev-0000000000000021"]}]}],
    )
    with pytest.raises(EvidenceValidationError, match="unsupported review code"):
        agents.run_crewai_review(
            evidence,
            model="openai/mock-model",
            config=AgenticConfig(enabled=True, model="openai/mock-model"),
        )
    assert len(_FakeCrew.instances) == 1


def test_optional_import_failure_has_project_specific_error(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def fail_import():
        def guarded(name, *args, **kwargs):
            if name == "crewai" or name.startswith("crewai."):
                raise ImportError("missing optional package")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded)
        return agents._load_optional_components()

    from fraudgraph.orchestration.errors import OrchestrationError

    with pytest.raises(OrchestrationError, match="optional dependency extra"):
        fail_import()


def test_unused_import_of_orchestration_does_not_import_crewai():
    import sys

    assert "crewai" not in sys.modules
