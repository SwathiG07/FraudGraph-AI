"""Settings for the offline orchestration foundation."""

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
