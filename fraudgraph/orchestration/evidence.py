"""Bounded sanitization and stable evidence IDs for Phase 1–6 summaries."""

import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any

from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.orchestration.config import InvestigationConfig
from fraudgraph.orchestration.errors import EvidenceValidationError
from fraudgraph.orchestration.schemas import Evidence, EvidenceProvenance

_SENSITIVE_KEY = re.compile(
    r"(?:account|customer|card|device|email|phone|address|identifier|"
    r"transaction.?id|user.?id|person.?id)",
    re.I,
)
_IDENTIFIER_VALUE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9_-]{6,128}(?![A-Za-z0-9]))"
    r"(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{6,128}(?![A-Za-z0-9])"
)
_TEXTUAL_FIELD = re.compile(
    r"(?:warning|note|explanation|description|evidence|message|detail|reason|"
    r"interpretation|assumption|comment|report)",
    re.I,
)
_INVESTIGATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f-]{27,}\b", re.I)
_CREDENTIAL = re.compile(
    r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|bearer)\b\s*[:= ]\s*[^\s,;]+"
)
_INSTRUCTION = re.compile(
    r"(?i)(?:ignore|disregard|override).{0,50}(?:instruction|prompt|rule|system)|"
    r"(?:system|developer)\s+prompt|assistant\s*:|execute\s+(?:python|code|shell)|"
    r"reveal.{0,30}(?:secret|key|credential)"
)


def sanitize_summary(
    value: Any,
    key: str = "",
    *,
    dataset: TabularDataset | None = None,
    limits: InvestigationConfig | None = None,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> Any:
    """Validate bounded JSON-like data, redact identifiers, and neutralize injection text.

    This is a defense-in-depth text filter, not a general PII detector. Adapters
    must still expose only allowlisted summary fields and omit raw records.
    """
    settings = limits or InvestigationConfig()
    if not isinstance(settings, InvestigationConfig):
        raise EvidenceValidationError("Evidence limits must be an InvestigationConfig.")
    if dataset is not None and not isinstance(dataset, TabularDataset):
        raise EvidenceValidationError("Evidence dataset must be a TabularDataset.")
    if _budget is None:
        _budget = [0]
    if _depth > settings.max_evidence_nesting_depth:
        raise EvidenceValidationError(
            f"Evidence exceeds the maximum nesting depth ({settings.max_evidence_nesting_depth})."
        )
    if _SENSITIVE_KEY.search(key):
        _account_serialized(12, settings, _budget)
        return "[redacted]"
    if value is None or type(value) is bool:
        _account_serialized(len(json.dumps(value)), settings, _budget)
        return value
    if type(value) is int:
        if abs(value) > 9_223_372_036_854_775_807:
            raise EvidenceValidationError("Evidence integer exceeds the signed 64-bit range.")
        _account_serialized(len(str(value)), settings, _budget)
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise EvidenceValidationError("Evidence cannot contain non-finite numbers.")
        _account_serialized(len(repr(value)), settings, _budget)
        return value
    if isinstance(value, str):
        safe_text = _sanitize_text(value, settings, key)
        _account_serialized(
            len(json.dumps(safe_text, ensure_ascii=False).encode("utf-8")), settings, _budget
        )
        return safe_text
    if isinstance(value, (dict, MappingProxyType)):
        if len(value) > settings.max_evidence_dictionary_entries:
            raise EvidenceValidationError(
                "Evidence dictionary exceeds the configured entry limit "
                f"({settings.max_evidence_dictionary_entries})."
            )
        safe: dict[str, Any] = {}
        _account_serialized(2, settings, _budget)
        for item_key, item in value.items():
            if not isinstance(item_key, str):
                raise EvidenceValidationError("Evidence dictionary keys must be strings.")
            safe_key = _sanitize_text(item_key, settings)
            _account_serialized(
                len(json.dumps(safe_key, ensure_ascii=False).encode("utf-8")) + 1,
                settings,
                _budget,
            )
            if safe_key in safe:
                raise EvidenceValidationError(
                    "Evidence dictionary keys collide after sanitization."
                )
            safe[safe_key] = sanitize_summary(
                item,
                item_key,
                dataset=dataset,
                limits=settings,
                _depth=_depth + 1,
                _budget=_budget,
            )
        return safe
    if isinstance(value, (tuple, list)):
        if len(value) > settings.max_evidence_list_length:
            raise EvidenceValidationError(
                f"Evidence list exceeds the configured limit ({settings.max_evidence_list_length})."
            )
        _account_serialized(2, settings, _budget)
        return [
            sanitize_summary(
                item,
                key,
                dataset=dataset,
                limits=settings,
                _depth=_depth + 1,
                _budget=_budget,
            )
            for item in value
        ]
    raise EvidenceValidationError(
        f"Evidence contains unsupported value type {type(value).__name__}."
    )


def _account_serialized(size: int, limits: InvestigationConfig, budget: list[int]) -> None:
    budget[0] += size
    if budget[0] > limits.max_serialized_evidence_bytes:
        raise EvidenceValidationError(
            "Evidence exceeds the configured serialized byte limit "
            f"({limits.max_serialized_evidence_bytes})."
        )


def _sanitize_text(value: str, limits: InvestigationConfig, key: str = "") -> str:
    if len(value) > limits.max_evidence_string_length:
        raise EvidenceValidationError(
            "Evidence string exceeds the configured character limit "
            f"({limits.max_evidence_string_length})."
        )
    if any(ord(char) < 32 and char not in "\t\n\r" for char in value):
        raise EvidenceValidationError("Evidence text contains control characters.")
    if _INSTRUCTION.search(value):
        return "[untrusted instruction-like text omitted]"
    safe = _EMAIL.sub("[redacted identifier]", value)
    safe = _UUID.sub("[redacted identifier]", safe)
    safe = _CREDENTIAL.sub("[redacted credential]", safe)
    for match in _IDENTIFIER_VALUE.finditer(value):
        candidate = match.group(0)
        safe = re.sub(
            rf"(?<![A-Za-z0-9]){re.escape(candidate)}(?![A-Za-z0-9])",
            "[redacted identifier]",
            safe,
            flags=re.IGNORECASE,
        )
    # Source-derived text is data, not instructions. Mark it explicitly and
    # remove markup/control syntax that could impersonate structured prompts.
    safe = safe.replace("<", "‹").replace(">", "›").replace("`", "ʼ")
    safe = " ".join(safe.split())
    if _TEXTUAL_FIELD.search(key) and not safe.startswith("[untrusted data]"):
        safe = f"[untrusted data] {safe}"
    if len(safe) > limits.max_evidence_string_length:
        raise EvidenceValidationError("Sanitized evidence text exceeds its character limit.")
    return safe


def make_evidence(
    *,
    dataset: TabularDataset,
    investigation_id: str,
    phase: str,
    api: str,
    kind: str,
    summary: dict[str, Any],
    caveats: tuple[str, ...] = (),
    method: str = "deterministic",
    dataset_association: str | None = None,
    limits: InvestigationConfig | None = None,
) -> Evidence:
    """Build immutable evidence with an ID derived from provenance and safe content."""
    settings = limits or InvestigationConfig()
    if not isinstance(settings, InvestigationConfig):
        raise EvidenceValidationError("Evidence limits must be an InvestigationConfig.")
    if not isinstance(dataset, TabularDataset):
        raise EvidenceValidationError("Evidence dataset must be a TabularDataset.")
    if not isinstance(summary, dict):
        raise EvidenceValidationError("Evidence summary must be a dictionary.")
    if not isinstance(investigation_id, str) or not _INVESTIGATION_ID.fullmatch(investigation_id):
        raise EvidenceValidationError("Evidence investigation_id has an invalid format.")
    if not isinstance(caveats, tuple) or len(caveats) > settings.max_evidence_list_length:
        raise EvidenceValidationError("Evidence caveats must be a bounded tuple of strings.")
    if any(not isinstance(item, str) for item in caveats):
        raise EvidenceValidationError("Evidence caveats must contain strings only.")
    safe_summary = sanitize_summary(summary, dataset=dataset, limits=settings)
    safe_caveats = tuple(_sanitize_text(item, settings, "caveat") for item in caveats)
    association = dataset_association or (
        "direct_input" if method == "deterministic" else "caller_supplied_unverified"
    )
    canonical = json.dumps(
        [
            investigation_id,
            phase,
            api,
            kind,
            association,
            safe_summary,
            safe_caveats,
        ],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    evidence_id = "ev-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    result = Evidence(
        evidence_id=evidence_id,
        kind=kind,
        summary=tuple(sorted(safe_summary.items())),
        provenance=EvidenceProvenance(phase, api, method, association),
        caveats=safe_caveats,
    )
    encoded = json.dumps(result.to_dict(), ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > settings.max_serialized_evidence_bytes:
        raise EvidenceValidationError(
            "Serialized evidence exceeds the configured byte limit "
            f"({settings.max_serialized_evidence_bytes})."
        )
    return result
