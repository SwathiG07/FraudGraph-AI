"""Closed-vocabulary validation tests use only synthetic evidence."""

import pytest

from fraudgraph.orchestration.agent_validation import (
    _AGENT_NAMES,
    AGENT_EVIDENCE_KINDS,
    ValidatedLeadSelection,
    ValidatedObservation,
    evidence_scopes,
    validate_agent_output,
    validate_lead_output,
)
from fraudgraph.orchestration.errors import EvidenceValidationError
from fraudgraph.orchestration.schemas import Evidence, EvidenceProvenance


def _evidence(evidence_id: str, kind: str, summary: dict) -> Evidence:
    phase_api = {
        "dataset_profile": ("1", "fraudgraph.ingestion.profile_dataset"),
        "model_diagnostics": ("4", "fraudgraph.explainability.diagnose_partition"),
        "graph_analysis": ("5", "fraudgraph.graph.analyze_graph"),
        "anomaly_summary": ("6", "fraudgraph.temporal.score_anomaly_detector"),
        "temporal_features": ("6", "fraudgraph.temporal.engineer_temporal_features"),
    }
    phase, api = phase_api[kind]
    return Evidence(
        evidence_id,
        kind,
        tuple(sorted(summary.items())),
        EvidenceProvenance(phase, api, "deterministic", "direct_input"),
    )


@pytest.fixture
def evidence_items():
    return (
        _evidence(
            "ev-0000000000000001",
            "dataset_profile",
            {
                "missing_cell_ratio": 0.2,
                "duplicate_row_count": 0,
                "constant_column_count": 0,
                "outlier_column_count": 0,
                "detected_leakage_issue_count": 0,
                "heuristic_leakage_warning_count": 0,
                "target": {"imbalance_detected": False},
            },
        ),
        _evidence(
            "ev-0000000000000002",
            "model_diagnostics",
            {"false_positive_count": 2, "false_negative_count": 0},
        ),
        _evidence("ev-0000000000000003", "graph_analysis", {"suspicious_pattern_count": 1}),
        _evidence("ev-0000000000000004", "anomaly_summary", {"anomaly_count": 3}),
    )


def test_agent_scopes_are_category_limited_and_ids_are_exact(evidence_items):
    scopes = evidence_scopes(evidence_items)
    assert scopes["data_quality"] == frozenset({"ev-0000000000000001"})
    assert scopes["model_evaluation"] == frozenset({"ev-0000000000000002"})
    assert scopes["network_temporal"] == frozenset({"ev-0000000000000003", "ev-0000000000000004"})
    assert all(isinstance(value, frozenset) for value in AGENT_EVIDENCE_KINDS.values())


def test_global_agent_permissions_are_immutable():
    with pytest.raises(TypeError):
        AGENT_EVIDENCE_KINDS["attacker"] = frozenset({"dataset_profile"})
    with pytest.raises(TypeError):
        AGENT_EVIDENCE_KINDS["data_quality"] = frozenset({"anomaly_summary"})
    with pytest.raises(AttributeError):
        AGENT_EVIDENCE_KINDS["data_quality"].add("anomaly_summary")
    with pytest.raises(AttributeError):
        _AGENT_NAMES.add("attacker")


def test_valid_signal_returns_typed_observation(evidence_items):
    output = {
        "observations": [
            {"code": "quality.missing_values", "evidence_ids": ["ev-0000000000000001"]}
        ]
    }
    assert validate_agent_output("data_quality", output, evidence_items) == (
        ValidatedObservation("data_quality", "quality.missing_values", ("ev-0000000000000001",)),
    )


@pytest.mark.parametrize(
    "output, message",
    [
        (
            {"observations": [{"code": "made.up", "evidence_ids": ["ev-0000000000000001"]}]},
            "unsupported",
        ),
        (
            {"observations": [{"code": "quality.missing_values", "evidence_ids": []}]},
            "requires",
        ),
        (
            {
                "observations": [
                    {"code": "quality.missing_values", "evidence_ids": ["ev-ffffffffffffffff"]}
                ]
            },
            "unknown",
        ),
        (
            {
                "observations": [
                    {
                        "code": "quality.missing_values",
                        "evidence_ids": ["ev-0000000000000001", "ev-0000000000000001"],
                    }
                ]
            },
            "duplicate",
        ),
        (
            {
                "observations": [
                    {"code": "quality.missing_values", "evidence_ids": ["ev-0000000000000002"]}
                ]
            },
            "outside the data_quality scope",
        ),
        (
            {
                "observations": [
                    {"code": "quality.constant_columns", "evidence_ids": ["ev-0000000000000001"]}
                ]
            },
            "not supported",
        ),
        (
            {
                "observations": [
                    {
                        "code": "quality.missing_values",
                        "evidence_ids": ["ev-0000000000000001"],
                        "explanation": "claim",
                    }
                ]
            },
            "only code and evidence_ids",
        ),
        ({"observations": [], "metrics": {"accuracy": 1.0}}, "prose and metrics"),
    ],
)
def test_rejects_unsupported_or_malformed_agent_output(evidence_items, output, message):
    with pytest.raises(EvidenceValidationError, match=message):
        validate_agent_output("data_quality", output, evidence_items)


def test_model_reviewer_cannot_reference_quality_evidence(evidence_items):
    output = {
        "observations": [
            {"code": "quality.missing_values", "evidence_ids": ["ev-0000000000000001"]}
        ]
    }
    with pytest.raises(EvidenceValidationError, match="outside the model_evaluation scope"):
        validate_agent_output("model_evaluation", output, evidence_items)


def test_rejects_duplicate_evidence_ids_in_collection(evidence_items):
    with pytest.raises(EvidenceValidationError, match="IDs must be unique"):
        evidence_scopes((evidence_items[0], evidence_items[0]))


def test_rejects_bad_agent_and_non_json_types(evidence_items):
    with pytest.raises(EvidenceValidationError, match="Unknown evidence reviewer"):
        validate_agent_output("unknown", {"observations": []}, evidence_items)
    with pytest.raises(EvidenceValidationError, match="non-JSON"):
        validate_agent_output("data_quality", {"observations": [object()]}, evidence_items)


def test_specialist_validator_does_not_accept_lead_authored_observations(evidence_items):
    with pytest.raises(EvidenceValidationError, match="use validate_lead_output"):
        validate_agent_output(
            "lead_investigator",
            {
                "observations": [
                    {
                        "code": "quality.missing_values",
                        "evidence_ids": ["ev-0000000000000001"],
                    }
                ]
            },
            evidence_items,
        )


def test_lead_can_only_prioritize_existing_specialist_observations(evidence_items):
    observations = (
        validate_agent_output(
            "data_quality",
            {
                "observations": [
                    {
                        "code": "quality.missing_values",
                        "evidence_ids": ["ev-0000000000000001"],
                    }
                ]
            },
            evidence_items,
        )[0],
        validate_agent_output(
            "model_evaluation",
            {
                "observations": [
                    {
                        "code": "model.false_positives",
                        "evidence_ids": ["ev-0000000000000002"],
                    }
                ]
            },
            evidence_items,
        )[0],
    )
    result = validate_lead_output(
        {
            "selections": [
                {
                    "agent": "model_evaluation",
                    "code": "model.false_positives",
                    "evidence_ids": ["ev-0000000000000002"],
                },
                {
                    "agent": "data_quality",
                    "code": "quality.missing_values",
                    "evidence_ids": ["ev-0000000000000001"],
                },
            ]
        },
        observations,
    )
    assert result == (
        ValidatedLeadSelection(1, observations[1]),
        ValidatedLeadSelection(2, observations[0]),
    )


@pytest.mark.parametrize(
    "selection, message",
    [
        (
            {
                "agent": "data_quality",
                "code": "quality.constant_columns",
                "evidence_ids": ["ev-0000000000000001"],
            },
            "not present",
        ),
        (
            {
                "agent": "data_quality",
                "code": "quality.missing_values",
                "evidence_ids": ["ev-ffffffffffffffff"],
            },
            "not present",
        ),
        (
            {
                "agent": "model_evaluation",
                "code": "quality.missing_values",
                "evidence_ids": ["ev-0000000000000001"],
            },
            "not present",
        ),
    ],
)
def test_lead_cannot_invent_codes_agents_or_references(selection, message, evidence_items):
    specialist = validate_agent_output(
        "data_quality",
        {
            "observations": [
                {"code": "quality.missing_values", "evidence_ids": ["ev-0000000000000001"]}
            ]
        },
        evidence_items,
    )
    with pytest.raises(EvidenceValidationError, match=message):
        validate_lead_output({"selections": [selection]}, specialist)


def test_lead_rejects_duplicate_selections(evidence_items):
    specialist = validate_agent_output(
        "data_quality",
        {
            "observations": [
                {"code": "quality.missing_values", "evidence_ids": ["ev-0000000000000001"]}
            ]
        },
        evidence_items,
    )
    item = {
        "agent": "data_quality",
        "code": "quality.missing_values",
        "evidence_ids": ["ev-0000000000000001"],
    }
    with pytest.raises(EvidenceValidationError, match="duplicates"):
        validate_lead_output({"selections": [item, item]}, specialist)


def test_lead_rejects_new_fields_and_missing_specialist_output():
    with pytest.raises(EvidenceValidationError, match="new observations and prose"):
        validate_lead_output({"observations": []}, ())
    with pytest.raises(EvidenceValidationError, match="validated specialist observations"):
        validate_lead_output({"selections": []}, (object(),))
    malformed = ValidatedObservation([], "quality.missing_values", ("ev-0000000000000001",))
    with pytest.raises(EvidenceValidationError, match="non-specialist"):
        validate_lead_output({"selections": []}, (malformed,))


def test_rejects_oversized_and_deep_outputs(evidence_items):
    with pytest.raises(EvidenceValidationError, match="16384 byte"):
        validate_agent_output("data_quality", " " * 16_385, evidence_items)
    nested = {"observations": []}
    cursor = nested
    for _ in range(10):
        cursor["nested"] = {}
        cursor = cursor["nested"]
    with pytest.raises(EvidenceValidationError, match="nesting depth"):
        validate_agent_output("data_quality", nested, evidence_items)


def test_extremely_deep_python_output_raises_project_error(evidence_items):
    nested = []
    cursor = nested
    for _ in range(10_000):
        child = []
        cursor.append(child)
        cursor = child
    output = {"observations": [], "nested": nested}
    with pytest.raises(EvidenceValidationError, match="nesting depth"):
        validate_agent_output("data_quality", output, evidence_items)


def test_accepts_json_text_but_only_with_the_closed_schema(evidence_items):
    output = (
        '{"observations":[{"code":"temporal.anomaly_signal",'
        '"evidence_ids":["ev-0000000000000004"]}]}'
    )
    result = validate_agent_output("network_temporal", output, evidence_items)
    assert result[0].code == "temporal.anomaly_signal"


def test_strict_json_rejects_duplicate_object_keys(evidence_items):
    output = '{"observations":[],"observations":[]}'
    with pytest.raises(EvidenceValidationError, match="unique keys"):
        validate_agent_output("data_quality", output, evidence_items)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonstandard_constants(evidence_items, constant):
    output = f'{{"observations":[],"unexpected":{constant}}}'
    with pytest.raises(EvidenceValidationError, match="standard constants"):
        validate_agent_output("data_quality", output, evidence_items)


def test_json_string_depth_is_bounded(evidence_items):
    output = '{"observations":[],"nested":' + "[" * 9 + "0" + "]" * 9 + "}"
    with pytest.raises(EvidenceValidationError, match="nesting depth"):
        validate_agent_output("data_quality", output, evidence_items)


def test_json_parser_recursion_error_is_converted(evidence_items):
    nesting = 1_500
    output = "{" * nesting + "}" * nesting
    with pytest.raises(EvidenceValidationError):
        validate_agent_output("data_quality", output, evidence_items)
