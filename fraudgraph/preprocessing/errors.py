"""Clear, user-facing errors from data splitting and preprocessing."""


class PreprocessingError(ValueError):
    """Raised when a dataset or preprocessing configuration cannot be applied."""
