"""Validated, deeply immutable schemas for investigations and reports."""

import json
import math
import re
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Literal

from fraudgraph.orchestration.errors import EvidenceValidationError, OrchestrationError

InvestigationMode = Literal["offline", "agentic"]
FindingConfidence = Literal["high", "moderate", "low"]
FindingSeverity = Literal["informational", "low", "moderate", "high"]

_PUBLIC_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,127}$")
_INVESTIGATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_EVIDENCE_ID = re.compile(r"^ev-[0-9a-f]{16}$")
_FINDING_CODE = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_SENSITIVE_COLUMN_TOKEN = re.compile(
    r"(?:^|[_ .-])(?:account|acct|customer|card|device|email|phone|address|"
    r"identifier|transaction|user|person|merchant|ip|uuid|guid|ssn|sin|passport|"
    r"national|tax|iban|routing|bank|social|birth|dob)(?:$|[_ .-])",
    re.I,
)
_API_BY_PHASE = {
    "1": {"fraudgraph.ingestion.profile_dataset"},
    "2": {
        "fraudgraph.preprocessing.split_dataset",
        "fraudgraph.preprocessing.prepare_dataset",
    },
    "3": {"fraudgraph.automl.train_and_compare"},
    "4": {
        "fraudgraph.explainability.diagnose_partition",
        "fraudgraph.explainability.explain_global",
        "fraudgraph.explainability.permutation_importance",
    },
    "5": {
        "fraudgraph.graph.analyze_graph",
        "fraudgraph.graph.build_historical_graph_features",
    },
    "6": {
        "fraudgraph.temporal.engineer_temporal_features",
        "fraudgraph.temporal.score_anomaly_detector",
    },
}
_EVIDENCE_KINDS = {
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


def _public_label(value: object, field: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not _PUBLIC_LABEL.fullmatch(value):
        raise OrchestrationError(
            f"{field} must be 1–128 safe letters, numbers, spaces, dots, underscores, or hyphens."
        )
    if ".." in value or re.search(
        r"(?:api[_-]?key|password|passwd|secret|access[_-]?token|bearer)\s*[:=]",
        value,
        re.I,
    ):
        raise OrchestrationError(f"{field} must not contain a path traversal or credential marker.")
    if re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", value, re.I):
        raise OrchestrationError(f"{field} must not contain an email address.")
    if re.search(r"(?:\+?\d[\d ().-]{8,}\d)", value):
        raise OrchestrationError(f"{field} must not contain a phone-like identifier.")
    return value


def _validate_investigation_id(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise OrchestrationError(f"{field} must be a string in the safe ID format.")
    if re.search(
        r"(?:password|api[_-]?key|secret|access[_-]?token|bearer)\s*[:=]",
        value,
        re.I,
    ):
        raise OrchestrationError(f"{field} must not contain credential markers.")
    if re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", value, re.I):
        raise OrchestrationError(f"{field} must not contain an email address.")
    if re.search(r"(?:\+?\d[\d ().-]{8,}\d)", value):
        raise OrchestrationError(f"{field} must not contain a phone-like identifier.")
    if not _INVESTIGATION_ID.fullmatch(value):
        raise OrchestrationError(f"{field} must match the safe 1–64 character ID format.")


def _llm_safe_label(value: str | None) -> str | None:
    """Mask sensitive-looking schema labels only in LLM-facing serialization."""
    if value is None:
        return None
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return None if _SENSITIVE_COLUMN_TOKEN.search(normalized) else value


def _freeze(value: Any, depth: int = 0) -> Any:
    """Copy only immutable, bounded JSON values; mutable input is never retained."""
    if depth > 8:
        raise EvidenceValidationError("Evidence exceeds the maximum nesting depth (8).")
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        if abs(value) > 9_223_372_036_854_775_807:
            raise EvidenceValidationError("Evidence integer exceeds the signed 64-bit range.")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise EvidenceValidationError("Evidence cannot contain non-finite numbers.")
        return value
    if isinstance(value, str):
        if len(value) > 500:
            raise EvidenceValidationError("Evidence string exceeds the 500 character limit.")
        return value
    if isinstance(value, dict):
        if len(value) > 100:
            raise EvidenceValidationError("Evidence dictionary exceeds the 100 entry limit.")
        if any(not isinstance(key, str) for key in value):
            raise EvidenceValidationError("Evidence dictionary keys must be strings.")
        return MappingProxyType({key: _freeze(item, depth + 1) for key, item in value.items()})
    if isinstance(value, MappingProxyType):
        return MappingProxyType({key: _freeze(item, depth + 1) for key, item in value.items()})
    if isinstance(value, tuple):
        if len(value) > 200:
            raise EvidenceValidationError("Evidence list exceeds the 200 item limit.")
        return tuple(_freeze(item, depth + 1) for item in value)
    if isinstance(value, list):
        if len(value) > 200:
            raise EvidenceValidationError("Evidence list exceeds the 200 item limit.")
        return tuple(_freeze(item, depth + 1) for item in value)
    raise EvidenceValidationError(
        f"Evidence contains unsupported value type {type(value).__name__}."
    )


def _plain(value: Any) -> Any:
    if isinstance(value, MappingProxyType):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class InvestigationRequest:
    """An in-memory request; path strings and unvalidated datasets are not accepted."""

    dataset: Any
    target_column: str | None = None
    investigation_id: str = "offline-investigation"
    requested_mode: InvestigationMode = "offline"

    def __post_init__(self) -> None:
        from fraudgraph.ingestion.schemas import TabularDataset

        if not isinstance(self.dataset, TabularDataset):
            raise OrchestrationError("dataset must be a validated TabularDataset instance.")
        try:
            source_name = self.dataset.source_name
            columns = self.dataset.columns
            rows = self.dataset.rows
            row_count = self.dataset.row_count
            column_count = self.dataset.column_count
            size_bytes = self.dataset.size_bytes
            file_format = self.dataset.file_format
        except (AttributeError, TypeError) as exc:
            raise OrchestrationError("dataset metadata is malformed.") from exc
        _public_label(source_name, "dataset source name")
        if (
            not isinstance(columns, tuple)
            or not columns
            or len(columns) > 5_000
            or any(not isinstance(name, str) or not name for name in columns)
            or any(len(name) > 500 for name in columns)
            or len(set(columns)) != len(columns)
        ):
            raise OrchestrationError("dataset columns must be unique, non-empty strings.")
        if not isinstance(rows, tuple) or any(
            not isinstance(row, tuple)
            or len(row) != len(columns)
            or any(value is not None and not isinstance(value, str) for value in row)
            for row in rows
        ):
            raise OrchestrationError(
                "dataset rows must be tuples of strings or nulls matching columns."
            )
        if type(row_count) is not int or row_count != len(rows):
            raise OrchestrationError("dataset row_count does not match its rows.")
        if type(column_count) is not int or column_count != len(columns):
            raise OrchestrationError("dataset column_count does not match its columns.")
        if type(size_bytes) is not int or size_bytes < 0 or file_format != "csv":
            raise OrchestrationError("dataset size or format metadata is invalid.")
        _validate_investigation_id(self.investigation_id, "investigation_id")
        _public_label(self.target_column, "target_column", optional=True)
        if self.target_column is not None and self.target_column not in columns:
            raise OrchestrationError(
                f"Target column {self.target_column!r} is not present in the dataset."
            )
        if not isinstance(self.requested_mode, str) or self.requested_mode not in {
            "offline",
            "agentic",
        }:
            raise OrchestrationError("requested_mode must be 'offline' or 'agentic'.")

    def to_dict(self) -> dict[str, object]:
        """Return metadata safe to include in a future LLM prompt."""
        return {
            "investigation_id": self.investigation_id,
            "dataset_name": _llm_safe_label(self.dataset.source_name),
            "row_count": self.dataset.row_count,
            "column_count": self.dataset.column_count,
            "target_column": _llm_safe_label(self.target_column),
            "requested_mode": self.requested_mode,
        }


@dataclass(frozen=True)
class EvidenceProvenance:
    """Allowlisted Phase API and honest dataset-association status."""

    phase: str
    api: str
    method: Literal["deterministic", "supplied_result"]
    dataset_association: Literal["direct_input", "caller_supplied_unverified"]

    def __post_init__(self) -> None:
        if not isinstance(self.phase, str) or self.phase not in _API_BY_PHASE:
            raise EvidenceValidationError("evidence phase must be one of '1' through '6'.")
        if not isinstance(self.api, str) or self.api not in _API_BY_PHASE[self.phase]:
            raise EvidenceValidationError("evidence API is not allowlisted for its phase.")
        if not isinstance(self.method, str) or self.method not in {
            "deterministic",
            "supplied_result",
        }:
            raise EvidenceValidationError(
                "evidence method must be deterministic or supplied_result."
            )
        if not isinstance(self.dataset_association, str) or self.dataset_association not in {
            "direct_input",
            "caller_supplied_unverified",
        }:
            raise EvidenceValidationError("dataset_association is not a permitted status.")


@dataclass(frozen=True)
class Evidence:
    """Sanitized evidence with deeply immutable, bounded JSON-compatible content."""

    evidence_id: str
    kind: str
    summary: tuple[tuple[str, Any], ...]
    provenance: EvidenceProvenance
    caveats: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not _EVIDENCE_ID.fullmatch(self.evidence_id):
            raise EvidenceValidationError(
                "evidence_id must match ev- followed by 16 lowercase hex characters."
            )
        if not isinstance(self.kind, str) or self.kind not in _EVIDENCE_KINDS:
            raise EvidenceValidationError("evidence kind is not allowlisted.")
        if not isinstance(self.provenance, EvidenceProvenance):
            raise EvidenceValidationError("evidence provenance must be an EvidenceProvenance.")
        if not isinstance(self.summary, tuple) or any(
            not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str)
            for item in self.summary
        ):
            raise EvidenceValidationError(
                "evidence summary must be a tuple of (string, value) pairs."
            )
        if len({key for key, _ in self.summary}) != len(self.summary) or len(self.summary) > 100:
            raise EvidenceValidationError(
                "evidence summary keys must be unique and at most 100 entries."
            )
        # The shared sanitizer also catches identifier patterns for direct constructor use.
        from fraudgraph.orchestration.evidence import sanitize_summary

        safe = sanitize_summary(dict(self.summary))
        frozen_summary = tuple(sorted((key, _freeze(value)) for key, value in safe.items()))
        object.__setattr__(self, "summary", frozen_summary)
        if not isinstance(self.caveats, tuple) or any(
            not isinstance(item, str) for item in self.caveats
        ):
            raise EvidenceValidationError("evidence caveats must be a tuple of strings.")
        if len(self.caveats) > 200:
            raise EvidenceValidationError("evidence caveats exceed the 200 item limit.")
        frozen_caveats = tuple(_freeze(sanitize_summary(item, "caveat")) for item in self.caveats)
        object.__setattr__(self, "caveats", frozen_caveats)
        encoded = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 65_536:
            raise EvidenceValidationError("serialized evidence exceeds the 65536 byte limit.")

    def to_dict(self) -> dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "summary": {key: _plain(value) for key, value in self.summary},
            "provenance": asdict(self.provenance),
            "caveats": list(self.caveats),
        }


@dataclass(frozen=True)
class Finding:
    """A validated, evidence-backed observation, never a fraud determination."""

    code: str
    title: str
    description: str
    severity: FindingSeverity
    confidence: FindingConfidence
    evidence_ids: tuple[str, ...]
    heuristic: bool = False

    def __post_init__(self) -> None:
        for field, value in (
            ("code", self.code),
            ("title", self.title),
            ("description", self.description),
        ):
            if not isinstance(value, str) or not value or len(value) > 500:
                raise OrchestrationError(
                    f"finding {field} must be a non-empty string of at most 500 characters."
                )
        if not _FINDING_CODE.fullmatch(self.code):
            raise OrchestrationError("finding code must be a lowercase machine-readable code.")
        if not isinstance(self.severity, str) or self.severity not in {
            "informational",
            "low",
            "moderate",
            "high",
        }:
            raise OrchestrationError(
                "finding severity must be informational, low, moderate, or high."
            )
        if not isinstance(self.confidence, str) or self.confidence not in {
            "high",
            "moderate",
            "low",
        }:
            raise OrchestrationError("finding confidence must be high, moderate, or low.")
        if (
            not isinstance(self.evidence_ids, tuple)
            or not self.evidence_ids
            or any(
                not isinstance(item, str) or not _EVIDENCE_ID.fullmatch(item)
                for item in self.evidence_ids
            )
        ):
            raise OrchestrationError("findings require a tuple of valid evidence IDs.")
        if type(self.heuristic) is not bool:
            raise OrchestrationError("finding heuristic must be a boolean.")
        from fraudgraph.orchestration.evidence import sanitize_summary

        for field in ("title", "description"):
            safe_text = sanitize_summary(getattr(self, field), field)
            object.__setattr__(self, field, safe_text)


@dataclass(frozen=True)
class InvestigationReport:
    """Deterministically assembled and cross-reference-validated report."""

    schema_version: int
    investigation_id: str
    dataset_name: str
    row_count: int
    column_count: int
    target_column: str | None
    evidence: tuple[Evidence, ...]
    findings: tuple[Finding, ...]
    limitations: tuple[str, ...]
    recommended_actions: tuple[str, ...]
    final_state: Literal["human_review_required"] = "human_review_required"
    fraud_determination: Literal["not_made"] = "not_made"

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise OrchestrationError("report schema_version must be integer 1.")
        _validate_investigation_id(self.investigation_id, "report investigation_id")
        _public_label(self.dataset_name, "report dataset_name")
        _public_label(self.target_column, "report target_column", optional=True)
        if type(self.row_count) is not int or self.row_count < 0:
            raise OrchestrationError("report row_count must be a non-negative integer.")
        if type(self.column_count) is not int or self.column_count <= 0:
            raise OrchestrationError("report column_count must be a positive integer.")
        if (
            not isinstance(self.evidence, tuple)
            or len(self.evidence) > 200
            or any(not isinstance(item, Evidence) for item in self.evidence)
        ):
            raise OrchestrationError(
                "report evidence must be a tuple of at most 200 Evidence objects."
            )
        if (
            not isinstance(self.findings, tuple)
            or len(self.findings) > 500
            or any(not isinstance(item, Finding) for item in self.findings)
        ):
            raise OrchestrationError(
                "report findings must be a tuple of at most 500 Finding objects."
            )
        known = {item.evidence_id for item in self.evidence}
        if len(known) != len(self.evidence):
            raise OrchestrationError("report evidence IDs must be unique.")
        if any(not set(item.evidence_ids) <= known for item in self.findings):
            raise OrchestrationError("report finding references a missing or unknown evidence ID.")
        for field, value in (
            ("limitations", self.limitations),
            ("recommended_actions", self.recommended_actions),
        ):
            if (
                not isinstance(value, tuple)
                or len(value) > 100
                or any(not isinstance(item, str) or not item or len(item) > 500 for item in value)
            ):
                raise OrchestrationError(
                    f"report {field} must be a tuple of non-empty short strings."
                )
            from fraudgraph.orchestration.evidence import sanitize_summary

            object.__setattr__(self, field, tuple(sanitize_summary(item, field) for item in value))
        if self.final_state != "human_review_required":
            raise OrchestrationError("report final_state must be human_review_required.")
        if self.fraud_determination != "not_made":
            raise OrchestrationError("report fraud_determination must be not_made.")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "investigation_id": self.investigation_id,
            "dataset_name": _llm_safe_label(self.dataset_name),
            "row_count": self.row_count,
            "column_count": self.column_count,
            "target_column": _llm_safe_label(self.target_column),
            "evidence": [item.to_dict() for item in self.evidence],
            "findings": [asdict(item) for item in self.findings],
            "limitations": list(self.limitations),
            "recommended_actions": list(self.recommended_actions),
            "final_state": self.final_state,
            "fraud_determination": self.fraud_determination,
        }
