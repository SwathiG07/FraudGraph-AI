"""Tests for the initial health response."""

from fraudgraph.health import get_health


def test_health_reports_service_and_ok_status() -> None:
    assert get_health() == {"service": "FraudGraph AI", "status": "ok"}
