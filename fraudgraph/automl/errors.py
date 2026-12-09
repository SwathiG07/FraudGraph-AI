"""Errors for model training, evaluation, tuning, and inference."""


class AutoMLError(ValueError):
    """Raised when AutoML inputs or training results are invalid."""


class OptionalDependencyError(AutoMLError):
    """Raised when an explicitly requested optional feature is unavailable."""
