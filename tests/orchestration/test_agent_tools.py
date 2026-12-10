"""Read-only evidence tool tests."""

import builtins
import importlib

import pytest

from fraudgraph.orchestration.errors import EvidenceValidationError
from fraudgraph.orchestration.schemas import Evidence, EvidenceProvenance
from fraudgraph.orchestration.tools import (
    EvidenceLookupRequest,
    build_evidence_tool,
)


def _evidence(evidence_id: str, kind: str, phase: str, api: str) -> Evidence:
    return Evidence(
        evidence_id,
        kind,
        (("row_count", 7),),
        EvidenceProvenance(phase, api, "deterministic", "direct_input"),
    )


@pytest.fixture
def evidence_items():
    return (
        _evidence(
            "ev-0000000000000011",
            "dataset_profile",
            "1",
            "fraudgraph.ingestion.profile_dataset",
        ),
        _evidence("ev-0000000000000012", "graph_analysis", "5", "fraudgraph.graph.analyze_graph"),
    )


def test_tool_retrieves_only_allowed_sanitized_evidence(evidence_items):
    tool = build_evidence_tool("data_quality", evidence_items)
    assert tool.allowed_evidence_ids == frozenset({"ev-0000000000000011"})
    result = tool.retrieve(EvidenceLookupRequest("ev-0000000000000011"))
    assert result["kind"] == "dataset_profile"
    assert result["summary"] == {"row_count": 7}
    result["summary"]["row_count"] = 99
    assert tool.retrieve("ev-0000000000000011")["summary"]["row_count"] == 7


def test_tool_rejects_unknown_or_out_of_scope_ids(evidence_items):
    tool = build_evidence_tool("data_quality", evidence_items)
    with pytest.raises(EvidenceValidationError, match="unknown or outside"):
        tool.retrieve("ev-0000000000000012")
    with pytest.raises(EvidenceValidationError, match="unknown or outside"):
        tool.run("ev-ffffffffffffffff")


@pytest.mark.parametrize("bad_id", ["../secret", "ev-ABCDEF0123456789", 12, None])
def test_request_schema_rejects_malformed_ids(bad_id):
    with pytest.raises(EvidenceValidationError, match="evidence_id"):
        EvidenceLookupRequest(bad_id)


def test_tool_rejects_invalid_agent_and_non_evidence_items(evidence_items):
    with pytest.raises(EvidenceValidationError, match="Unknown evidence reviewer"):
        build_evidence_tool("not-an-agent", evidence_items)
    with pytest.raises(EvidenceValidationError, match="invalid item"):
        build_evidence_tool("data_quality", (object(),))


def test_tool_module_does_not_import_crewai(monkeypatch):
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "crewai" or name.startswith("crewai."):
            raise AssertionError("CrewAI must not be imported by the evidence tool")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    import fraudgraph.orchestration.tools as tools_module

    importlib.reload(tools_module)


def test_tool_returns_only_sanitized_evidence_not_source_records():
    item = Evidence(
        "ev-0000000000000013",
        "dataset_profile",
        (("account_id", "customer-raw-8831"), ("row_count", 7)),
        EvidenceProvenance(
            "1", "fraudgraph.ingestion.profile_dataset", "deterministic", "direct_input"
        ),
    )
    result = build_evidence_tool("data_quality", (item,)).retrieve("ev-0000000000000013")
    assert "rows" not in result
    assert result["summary"]["account_id"] == "[redacted]"
    assert "customer-raw-8831" not in repr(result)
