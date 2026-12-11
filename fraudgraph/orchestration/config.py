"""Settings for the offline orchestration foundation."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class InvestigationConfig:
    """Deterministic workflow controls; agentic mode is reserved for a later stage."""

    max_findings: int = 50
    include_column_summaries: bool = True
    max_evidence_nesting_depth: int = 8
    max_evidence_dictionary_entries: int = 100
    max_evidence_list_length: int = 200
    max_evidence_string_length: int = 500
    max_serialized_evidence_bytes: int = 65_536

    def __post_init__(self) -> None:
        if type(self.max_findings) is not int or not 1 <= self.max_findings <= 500:
            raise ValueError("max_findings must be an integer in [1, 500]")
        if type(self.include_column_summaries) is not bool:
            raise ValueError("include_column_summaries must be a boolean")
        for field, value, minimum, maximum in (
            ("max_evidence_nesting_depth", self.max_evidence_nesting_depth, 1, 8),
            ("max_evidence_dictionary_entries", self.max_evidence_dictionary_entries, 1, 100),
            ("max_evidence_list_length", self.max_evidence_list_length, 1, 200),
            ("max_evidence_string_length", self.max_evidence_string_length, 32, 500),
            ("max_serialized_evidence_bytes", self.max_serialized_evidence_bytes, 1_024, 65_536),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{field} must be an integer in [{minimum}, {maximum}].")


@dataclass(frozen=True)
class AgenticConfig:
    """Explicit optional CrewAI settings; provider credentials stay in provider env vars."""

    enabled: bool = False
    model: str | None = None
    max_execution_time_seconds: int = 60
    max_agent_iterations: int = 4

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean.")
        if self.model is not None and (not isinstance(self.model, str) or len(self.model) > 160):
            raise ValueError("model must be a string of at most 160 characters or None.")
        if (
            type(self.max_execution_time_seconds) is not int
            or not 1 <= self.max_execution_time_seconds <= 600
        ):
            raise ValueError("max_execution_time_seconds must be an integer in [1, 600].")
        if type(self.max_agent_iterations) is not int or not 1 <= self.max_agent_iterations <= 10:
            raise ValueError("max_agent_iterations must be an integer in [1, 10].")

    @classmethod
    def from_environment(cls, *, enabled: bool = False) -> AgenticConfig:
        """Read only the model identifier; never load dotenv or provider credentials."""
        return cls(enabled=enabled, model=os.environ.get("FRAUDGRAPH_AGENT_MODEL") or None)

    def resolve_model(self) -> str | None:
        """Return an explicit model or the one configured in the process environment."""
        return self.model or os.environ.get("FRAUDGRAPH_AGENT_MODEL") or None
