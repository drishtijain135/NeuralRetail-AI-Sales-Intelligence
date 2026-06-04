"""
app/core/logging.py
───────────────────
Structured logging configuration using loguru.
Supports JSON and text formats with file rotation.
"""

import sys
from pathlib import Path

from loguru import logger

from app.core.config import settings


def setup_logging() -> None:
    """Configure loguru logger with structured output."""
    # Remove default handler
    logger.remove()

    log_level = settings.LOG_LEVEL
    log_format_json = (
        '{"time": "{time:YYYY-MM-DD HH:mm:ss.SSS}", '
        '"level": "{level}", '
        '"module": "{module}", '
        '"function": "{function}", '
        '"line": {line}, '
        '"message": "{message}"}'
    )
    log_format_text = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    fmt = log_format_json if settings.LOG_FORMAT == "json" else log_format_text

    # Console handler
    logger.remove()

    logger.add(
        sys.stderr,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        level="INFO",
    )

    # File handler with rotation
    log_file = Path(settings.LOG_FILE)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(
        str(log_file),
        format=fmt,
        level=log_level,
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        serialize=(settings.LOG_FORMAT == "json"),
    )

    logger.info(
        f"Logging configured | level={log_level} | format={settings.LOG_FORMAT}"
    )


# Run on import
setup_logging()

__all__ = ["logger"]
