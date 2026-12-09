"""Application configuration helpers."""

import logging
import os


def configure_logging() -> None:
    """Configure standard-library logging from FRAUDGRAPH_LOG_LEVEL."""
    requested_level = os.getenv("FRAUDGRAPH_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, requested_level, None)
    if not isinstance(level, int):
        raise ValueError(
            "FRAUDGRAPH_LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR, or CRITICAL."
        )

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
