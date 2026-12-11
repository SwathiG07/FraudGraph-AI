"""Strict validation for bounded, evidence-backed agent review signals.

This module deliberately has no CrewAI or Pydantic dependency. Agent output is
treated as untrusted input and may contain only closed review codes and IDs.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable

from fraudgraph.orchestration.errors import EvidenceValidationError
from fraudgraph.orchestration.schemas import Evidence

MAX_AGENT_OUTPUT_BYTES = 16_384
MAX_OBSERVATIONS = 32
MAX_EVIDENCE_REFERENCES = 8
_SPECIALIST_NAMES = frozenset({"data_quality", "model_evaluation", "network_temporal"})
_AGENT_NAMES = _SPECIALIST_NAMES | frozenset({"lead_investigator"})

AGENT_EVIDENCE_KINDS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "data_quality": frozenset({"dataset_profile", "data_split", "preprocessing_summary"}),
        "model_evaluation": frozenset(
            {
                "data_split",
                "preprocessing_summary",
                "model_evaluation",
                "model_diagnostics",
                "global_explanation",
                "permutation_importance",
            }
        ),
        "network_temporal": frozenset(
            {
                "data_split",
                "graph_analysis",
                "graph_features",
                "temporal_features",
                "anomaly_summary",
            }
        ),
        # Lead review can compare validated observations against the collected
        # summaries, but still has access only to this investigation's evidence.
        "lead_investigator": frozenset(
            {
                "dataset_profile",
                "data_split",
                "preprocessing_summary",
                "model_evaluation",
                "model_diagnostics",
                "global_explanation",
                "permutation_importance",
                "graph_analysis",
                "graph_features",
                "temporal_features",
                "anomaly_summary",
            }
        ),
    }
)


@dataclass(frozen=True)
class ValidatedObservation:
    """Closed, validated signal; deterministic code supplies all rendered text."""

    agent: str
    code: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ValidatedLeadSelection:
    """A specialist observation selected by the lead, ordered by priority."""

    priority: int
    observation: ValidatedObservation


def evidence_scopes(evidence: tuple[Evidence, ...]) -> dict[str, frozenset[str]]:
    """Return exact available evidence IDs for each agent's category allowlist."""
    items = _validate_evidence_collection(evidence)
    return {
        agent: frozenset(item.evidence_id for item in items if item.kind in allowed_kinds)
        for agent, allowed_kinds in AGENT_EVIDENCE_KINDS.items()
    }


def permitted_evidence_kinds(agent: str) -> frozenset[str]:
    """Return the fixed category scope for a known agent name."""
    if not isinstance(agent, str) or agent not in AGENT_EVIDENCE_KINDS:
        raise EvidenceValidationError("Unknown evidence reviewer.")
    return AGENT_EVIDENCE_KINDS[agent]


def permitted_review_codes(agent: str) -> frozenset[str]:
    """Return specialist codes whose deterministic evidence kinds fit the agent scope."""
    if not isinstance(agent, str) or agent not in _SPECIALIST_NAMES:
        raise EvidenceValidationError("Review codes are available to specialist reviewers only.")
    return frozenset(
        code
        for code, predicate in _REVIEW_CODES.items()
        if predicate.kinds <= AGENT_EVIDENCE_KINDS[agent]
    )


def review_evidence_kinds(agent: str) -> frozenset[str]:
    """Return evidence categories that can support at least one code for a specialist."""
    codes = permitted_review_codes(agent)
    return frozenset(kind for code in codes for kind in _REVIEW_CODES[code].kinds)


def validate_agent_output(
    agent: str,
    output: object,
    evidence: tuple[Evidence, ...],
) -> tuple[ValidatedObservation, ...]:
    """Validate a JSON-like structured response and return immutable observations.

    Accepted shape: ``{"observations": [{"code": ..., "evidence_ids": [...]}]}``.
    Extra properties, including prose, metrics, scores, and recommendations, are
    rejected rather than ignored.
    """
    if not isinstance(agent, str) or agent not in _AGENT_NAMES:
        raise EvidenceValidationError("Unknown evidence reviewer.")
    if agent not in _SPECIALIST_NAMES:
        raise EvidenceValidationError(
            "validate_agent_output accepts specialist reviewers only; use validate_lead_output."
        )
    items = _validate_evidence_collection(evidence)
    by_id = {item.evidence_id: item for item in items}
    scoped_ids = evidence_scopes(items)[agent]
    output = _decode_output(output)

    if not isinstance(output, dict) or set(output) != {"observations"}:
        raise EvidenceValidationError(
            "Agent output must contain only observations; prose and metrics are forbidden."
        )
    raw_observations = output["observations"]
    if not isinstance(raw_observations, list) or len(raw_observations) > MAX_OBSERVATIONS:
        raise EvidenceValidationError("observations must be a list of at most 32 items.")

    observations: list[ValidatedObservation] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for index, raw in enumerate(raw_observations):
        if not isinstance(raw, dict) or set(raw) != {"code", "evidence_ids"}:
            raise EvidenceValidationError(
                f"observation {index} must contain only code and evidence_ids."
            )
        code = raw["code"]
        ids = raw["evidence_ids"]
        if not isinstance(code, str) or code not in _REVIEW_CODES:
            raise EvidenceValidationError(f"observation {index} has an unsupported review code.")
        if not isinstance(ids, list) or not ids or len(ids) > MAX_EVIDENCE_REFERENCES:
            raise EvidenceValidationError(
                f"observation {index} requires 1–{MAX_EVIDENCE_REFERENCES} evidence IDs."
            )
        if any(not isinstance(item, str) for item in ids):
            raise EvidenceValidationError(f"observation {index} evidence IDs must be strings.")
        if len(ids) != len(set(ids)):
            raise EvidenceValidationError(f"observation {index} contains duplicate evidence IDs.")
        for evidence_id in ids:
            if not _EVIDENCE_ID.fullmatch(evidence_id) or evidence_id not in by_id:
                raise EvidenceValidationError(
                    f"observation {index} references a missing or unknown evidence ID."
                )
            if evidence_id not in scoped_ids:
                raise EvidenceValidationError(
                    f"observation {index} references evidence outside the {agent} scope."
                )
        predicate = _REVIEW_CODES[code]
        cited = [by_id[evidence_id] for evidence_id in ids]
        if any(item.kind not in predicate.kinds for item in cited):
            raise EvidenceValidationError(
                f"observation {index} cites evidence of a category unsupported by {code}."
            )
        if not any(predicate.matches(item) for item in cited):
            raise EvidenceValidationError(
                f"observation {index} is not supported by the cited deterministic evidence."
            )
        key = (code, tuple(sorted(ids)))
        if key in seen:
            raise EvidenceValidationError(f"observation {index} duplicates an earlier observation.")
        seen.add(key)
        observations.append(ValidatedObservation(agent, code, tuple(ids)))
    return tuple(observations)


def validate_lead_output(
    output: object,
    specialist_observations: tuple[ValidatedObservation, ...],
) -> tuple[ValidatedLeadSelection, ...]:
    """Validate lead prioritization against observations already validated for specialists.

    Selection order is priority order. The lead cannot add a code, alter a
    specialist identity, or change any evidence reference.
    """
    if (
        not isinstance(specialist_observations, tuple)
        or len(specialist_observations) > MAX_OBSERVATIONS * len(_SPECIALIST_NAMES)
        or any(not isinstance(item, ValidatedObservation) for item in specialist_observations)
    ):
        raise EvidenceValidationError(
            "specialist_observations must be a tuple of validated specialist observations."
        )
    available: dict[tuple[str, str, tuple[str, ...]], ValidatedObservation] = {}
    for observation in specialist_observations:
        if not isinstance(observation.agent, str) or observation.agent not in _SPECIALIST_NAMES:
            raise EvidenceValidationError("lead input contains a non-specialist observation.")
        if not isinstance(observation.code, str) or observation.code not in _REVIEW_CODES:
            raise EvidenceValidationError("lead input contains an unknown review code.")
        if not _REVIEW_CODES[observation.code].kinds <= AGENT_EVIDENCE_KINDS[observation.agent]:
            raise EvidenceValidationError("lead input has a code outside its specialist scope.")
        if (
            not isinstance(observation.evidence_ids, tuple)
            or not observation.evidence_ids
            or len(observation.evidence_ids) > MAX_EVIDENCE_REFERENCES
            or any(
                not isinstance(item, str) or not _EVIDENCE_ID.fullmatch(item)
                for item in observation.evidence_ids
            )
            or len(observation.evidence_ids) != len(set(observation.evidence_ids))
        ):
            raise EvidenceValidationError("lead input contains invalid evidence references.")
        key = (observation.agent, observation.code, observation.evidence_ids)
        if key in available:
            raise EvidenceValidationError("specialist_observations contains duplicates.")
        available[key] = observation

    output = _decode_output(output)
    if not isinstance(output, dict) or set(output) != {"selections"}:
        raise EvidenceValidationError(
            "Lead output must contain only selections; new observations and prose are forbidden."
        )
    raw_selections = output["selections"]
    if not isinstance(raw_selections, list) or len(raw_selections) > MAX_OBSERVATIONS:
        raise EvidenceValidationError("selections must be a list of at most 32 items.")

    selections: list[ValidatedLeadSelection] = []
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    for index, raw in enumerate(raw_selections):
        if not isinstance(raw, dict) or set(raw) != {"agent", "code", "evidence_ids"}:
            raise EvidenceValidationError(
                f"selection {index} must contain only agent, code, and evidence_ids."
            )
        agent, code, evidence_ids = raw["agent"], raw["code"], raw["evidence_ids"]
        if not isinstance(agent, str) or agent not in _SPECIALIST_NAMES:
            raise EvidenceValidationError(f"selection {index} has an invalid specialist agent.")
        if not isinstance(code, str) or code not in _REVIEW_CODES:
            raise EvidenceValidationError(f"selection {index} has an unknown review code.")
        if not isinstance(evidence_ids, list) or any(
            not isinstance(item, str) for item in evidence_ids
        ):
            raise EvidenceValidationError(f"selection {index} has malformed evidence references.")
        key = (agent, code, tuple(evidence_ids))
        if key not in available:
            raise EvidenceValidationError(
                f"selection {index} is not present in validated specialist output."
            )
        if key in seen:
            raise EvidenceValidationError(f"selection {index} duplicates an earlier selection.")
        seen.add(key)
        selections.append(ValidatedLeadSelection(len(selections) + 1, available[key]))
    return tuple(selections)


@dataclass(frozen=True)
class _ReviewPredicate:
    kinds: frozenset[str]
    matches: Callable[[Evidence], bool]


_EVIDENCE_ID = re.compile(r"^ev-[0-9a-f]{16}$")
_REVIEW_CODES: Mapping[str, _ReviewPredicate] = MappingProxyType(
    {
        "quality.missing_values": _ReviewPredicate(
            frozenset({"dataset_profile"}),
            lambda item: _number(item, "missing_cell_ratio") > 0,
        ),
        "quality.duplicate_rows": _ReviewPredicate(
            frozenset({"dataset_profile"}), lambda item: _number(item, "duplicate_row_count") > 0
        ),
        "quality.constant_columns": _ReviewPredicate(
            frozenset({"dataset_profile"}), lambda item: _number(item, "constant_column_count") > 0
        ),
        "quality.outliers": _ReviewPredicate(
            frozenset({"dataset_profile"}), lambda item: _number(item, "outlier_column_count") > 0
        ),
        "quality.target_imbalance": _ReviewPredicate(
            frozenset({"dataset_profile"}),
            lambda item: _nested(item, "target", "imbalance_detected") is True,
        ),
        "quality.detected_leakage": _ReviewPredicate(
            frozenset({"dataset_profile"}),
            lambda item: _number(item, "detected_leakage_issue_count") > 0,
        ),
        "quality.heuristic_leakage": _ReviewPredicate(
            frozenset({"dataset_profile"}),
            lambda item: _number(item, "heuristic_leakage_warning_count") > 0,
        ),
        "model.false_positives": _ReviewPredicate(
            frozenset({"model_diagnostics"}), lambda item: _number(item, "false_positive_count") > 0
        ),
        "model.false_negatives": _ReviewPredicate(
            frozenset({"model_diagnostics"}), lambda item: _number(item, "false_negative_count") > 0
        ),
        "network.suspicious_patterns": _ReviewPredicate(
            frozenset({"graph_analysis"}),
            lambda item: _number(item, "suspicious_pattern_count") > 0,
        ),
        "network.unavailable_features": _ReviewPredicate(
            frozenset({"graph_features"}),
            lambda item: _number(item, "unavailable_feature_count") > 0,
        ),
        "temporal.unavailable_features": _ReviewPredicate(
            frozenset({"temporal_features"}),
            lambda item: _number(item, "unavailable_feature_count") > 0,
        ),
        "temporal.anomaly_signal": _ReviewPredicate(
            frozenset({"anomaly_summary"}), lambda item: _number(item, "anomaly_count") > 0
        ),
    }
)


def _number(item: Evidence, key: str) -> int | float:
    value = dict(item.summary).get(key)
    if type(value) not in {int, float}:
        return 0
    return value


def _nested(item: Evidence, key: str, child: str) -> object:
    value = dict(item.summary).get(key)
    return value.get(child) if isinstance(value, dict) else None


def _validate_evidence_collection(evidence: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
    if not isinstance(evidence, tuple) or len(evidence) > 200:
        raise EvidenceValidationError("evidence must be a tuple of at most 200 Evidence items.")
    if any(not isinstance(item, Evidence) for item in evidence):
        raise EvidenceValidationError("evidence contains an invalid item.")
    ids = [item.evidence_id for item in evidence]
    if len(ids) != len(set(ids)):
        raise EvidenceValidationError("evidence IDs must be unique.")
    return evidence


def _decode_output(output: object) -> object:
    """Decode bounded strict JSON or validate an already-decoded JSON value."""
    if isinstance(output, (str, bytes, bytearray)):
        try:
            text = output if isinstance(output, str) else bytes(output).decode("utf-8")
            encoded = text.encode("utf-8")
        except (UnicodeDecodeError, UnicodeEncodeError) as exc:
            raise EvidenceValidationError("Agent output is not valid UTF-8 text.") from exc
        if len(encoded) > MAX_AGENT_OUTPUT_BYTES:
            raise EvidenceValidationError("Agent output exceeds the 16384 byte limit.")
        try:
            output = json.loads(
                text,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
        except RecursionError as exc:
            raise EvidenceValidationError("Agent output exceeds the parser nesting limit.") from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise EvidenceValidationError(
                "Agent output must be strict JSON with unique keys and standard constants."
            ) from exc
    try:
        _check_json_value(output, depth=0)
    except RecursionError as exc:
        raise EvidenceValidationError(
            "Agent output exceeds the maximum nesting depth (8)."
        ) from exc
    try:
        encoded = json.dumps(
            output,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except RecursionError as exc:
        raise EvidenceValidationError(
            "Agent output exceeds the maximum nesting depth (8)."
        ) from exc
    except (TypeError, ValueError) as exc:
        raise EvidenceValidationError("Agent output is not valid bounded JSON data.") from exc
    if len(encoded) > MAX_AGENT_OUTPUT_BYTES:
        raise EvidenceValidationError("Agent output exceeds the 16384 byte limit.")
    return output


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant {value}")


def _check_json_value(value: object, *, depth: int) -> None:
    if depth > 8:
        raise EvidenceValidationError("Agent output exceeds the maximum nesting depth (8).")
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise EvidenceValidationError("Agent output cannot contain non-finite numbers.")
        return
    if isinstance(value, str):
        if len(value) > MAX_AGENT_OUTPUT_BYTES:
            raise EvidenceValidationError("Agent output string exceeds the byte limit.")
        return
    if isinstance(value, list):
        if len(value) > MAX_OBSERVATIONS * (MAX_EVIDENCE_REFERENCES + 1):
            raise EvidenceValidationError("Agent output list exceeds the item limit.")
        for item in value:
            _check_json_value(item, depth=depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 16 or any(not isinstance(key, str) for key in value):
            raise EvidenceValidationError("Agent output dictionary is malformed or oversized.")
        for key, item in value.items():
            _check_json_value(key, depth=depth + 1)
            _check_json_value(item, depth=depth + 1)
        return
    raise EvidenceValidationError("Agent output contains a non-JSON value.")
