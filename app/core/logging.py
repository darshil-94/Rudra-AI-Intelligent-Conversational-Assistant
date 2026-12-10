"""Structured logging setup for Rudra AI."""

import logging
import sys

from app.core.config import get_settings


def setup_logging() -> logging.Logger:
    """Configure application-wide structured logging."""
    settings = get_settings()
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    return logging.getLogger("rudra")


logger = setup_logging()
