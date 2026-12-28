"""Which plugin made a model (D27 §7): a model a plugin's training program writes names that plugin in a small file
beside its weights, so a step that meets it on a process without plugins loads them first, and a platform without the
plugin says which one is missing instead of failing on an unknown format."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

MADE_BY_FILE = "made_by_plugin.json"


def mark_made_by_plugin(model_dir: str | Path, plugin: str) -> None:
    """Record in ``model_dir`` that ``plugin`` made the model there."""
    (Path(model_dir) / MADE_BY_FILE).write_text(json.dumps({"plugin": plugin}), encoding="utf-8")


def made_by_plugin(model_path: str | Path) -> str | None:
    """The plugin that made the model at ``model_path`` (a folder), or None for a model of the core."""
    marker = Path(model_path) / MADE_BY_FILE
    if not marker.is_file():
        return None
    try:
        plugin = json.loads(marker.read_text(encoding="utf-8")).get("plugin")
    except (OSError, ValueError, AttributeError):
        logger.warning("Unreadable %s in %s", MADE_BY_FILE, model_path, exc_info=True)
        return None
    return str(plugin) if plugin else None
