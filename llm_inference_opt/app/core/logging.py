"""Logging configuration for the application."""

import logging
from logging import Logger

from ..config import settings


def configure_logging() -> Logger:
    """Configure root logger with a basic format."""

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    logger = logging.getLogger("llm_inference_opt")
    return logger


logger = configure_logging()
