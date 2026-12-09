"""Domain errors for graph construction and analysis."""


class GraphError(ValueError):
    """Raised when graph input configuration or data are invalid."""


class GraphResourceLimitError(GraphError):
    """Raised when an explicitly configured graph resource limit is exceeded."""
