"""Disk size of a stored file or folder."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_SIZE_SCAN_FILES = 10_000  # a folder with more files is measured on its first files only


def folder_size(path: Path) -> int | None:
    """Bytes of a file or folder; None when it is not on this machine. Entries that cannot be read are skipped
    (a deployment may point at a folder this process cannot list)."""
    try:
        if path.is_file():
            return path.stat().st_size
        if not path.is_dir():
            return None
    except OSError as exc:
        logger.info("Cannot size %s: %s", path, exc)
        return None
    total = 0
    try:
        for i, file in enumerate(path.rglob("*")):
            if i >= MAX_SIZE_SCAN_FILES:
                break
            try:
                if file.is_file() and not file.is_symlink():
                    total += file.stat().st_size
            except OSError as exc:
                logger.info("Cannot size %s: %s", file, exc)
    except OSError as exc:
        logger.info("Cannot list %s: %s", path, exc)
    return total
