"""Errors for deterministic investigation orchestration."""


class OrchestrationError(ValueError):
    """Raised when an investigation request or evidence is invalid."""


class EvidenceValidationError(OrchestrationError):
    """Raised when evidence is malformed or cannot be safely sanitized."""
