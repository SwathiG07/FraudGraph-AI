"""Domain errors for temporal and anomaly workflows."""


class TemporalError(ValueError):
    """Raised for invalid temporal inputs or unsafe scoring requests."""


class AnomalyError(ValueError):
    """Raised when anomaly detection cannot be fitted or scored safely."""
