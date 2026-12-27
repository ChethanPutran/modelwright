"""Root logging set-up: console and optional file handler."""

import logging
import sys
from collections.abc import Iterable
from datetime import datetime

MASK = "***"
MIN_HIDDEN_CHARS = 6  # a shorter value ("on", "1234") would also blank ordinary words and numbers

_hidden: set[str] = set()  # secret values this process has read or stored


def maskable_parts(value: str) -> set[str]:
    """The value and, for one of several lines (a JSON key file), each line: logs are cut at line ends."""
    return {
        p for p in (value, value.strip(), *(line.strip() for line in value.splitlines())) if len(p) >= MIN_HIDDEN_CHARS
    }


def hide_in_logs(values: Iterable[str]) -> None:
    """Replace these secret values with ``***`` in every later log line of this process (ISS-0081)."""
    for value in values:
        _hidden.update(maskable_parts(value))


class RedactingFormatter(logging.Formatter):
    """Formats a record, then hides the known secret values in the whole text, tracebacks included."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for value in sorted(_hidden, key=len, reverse=True):
            text = text.replace(value, MASK)
        return text


def setup_logging(log_level: str = "INFO", log_file: str | None = None) -> logging.Logger:
    """
    Setup logging configuration
    """
    # Create formatter
    formatter = RedactingFormatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Create logger for the application
    logger = logging.getLogger("modelwright")
    logger.info(f"Logging initialized at {datetime.now().isoformat()}")
    
    return logger