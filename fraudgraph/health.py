"""Basic application health information."""

from typing import Literal, TypedDict


class HealthStatus(TypedDict):
    """Health response returned by the initial application entry point."""

    service: str
    status: Literal["ok"]


def get_health() -> HealthStatus:
    """Return process-level health; this does not imply downstream services exist."""
    return {"service": "FraudGraph AI", "status": "ok"}
