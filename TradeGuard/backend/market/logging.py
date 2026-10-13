from __future__ import annotations

import logging

try:
    import structlog
except ImportError:  # pragma: no cover
    structlog = None


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(message)s")
    if structlog:
        structlog.configure(
            processors=[structlog.processors.TimeStamper(fmt="iso"), structlog.processors.JSONRenderer()],
            wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level.upper(), logging.INFO)),
        )


def get_logger(name: str = "tradeguard.market"):
    return structlog.get_logger(name) if structlog else logging.getLogger(name)

