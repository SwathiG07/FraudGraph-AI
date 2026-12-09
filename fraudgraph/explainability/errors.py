"""Errors for model explainability and diagnostics."""


class ExplainabilityError(ValueError):
    """Raised when an explanation or diagnostic cannot be computed reliably."""


class OptionalExplainabilityDependencyError(ExplainabilityError):
    """Raised when a requested optional explainability dependency is unavailable."""
