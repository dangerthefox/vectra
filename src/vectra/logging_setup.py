"""Centralized Loguru configuration."""

import sys

from loguru import logger


def configure_logging() -> None:
    """Configure readable console logs for the desktop application."""
    logger.remove()
    logger.add(sys.stderr, level="INFO", colorize=True, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")
