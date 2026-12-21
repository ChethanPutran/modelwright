"""Project scoping shared by the stores (ISS-0045).

Runs, model graphs and datasets record the project they belong to; anything made before projects existed, or
without one, is in the shared default project.

Step outputs are written under a folder of their project (ISS-0416): ``<storage>/<kind>/<project>/<name>``, for
example ``var/models/training/p_1a2b3c4d5e6f/<job id>``, so the project of a path can be read from the path itself
(``path_project``). Outputs written before this layout have no project folder; the run registry still knows them.
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from pathlib import Path
from typing import Any

DEFAULT_PROJECT = "default"

# Project ids: the default project, or "p_" and 12 hex digits (identity/store.py create_project).
PROJECT_ID_RE = re.compile(r"default|p_[0-9a-f]{12}")
# A project id that may name a folder: without auth any X-Project-Id is accepted, so only path characters are refused.
PROJECT_FOLDER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

# Parts of a path below a storage root up to its project folder: <kind>/<project>.
KIND_AND_PROJECT = 2

# The project of the API request being handled (set by the auth middleware; None outside requests). Jobs created
# while handling a request belong to it (ISS-0046).
request_project: ContextVar[str | None] = ContextVar("request_project", default=None)


def project_of(record: dict[str, Any]) -> str:
    return str(record.get("project_id") or DEFAULT_PROJECT)


def job_project(job: Any) -> str:
    """The project of a job: the one its run stamped in its metadata, else the default project."""
    return project_of(getattr(job, "metadata", None) or {})


def project_output_path(root: Path | str, kind: str, project_id: str | None, name: str) -> Path:
    """Where a step of ``project_id`` writes an output of ``kind`` by default: ``<root>/<kind>/<project>/<name>``."""
    return Path(root) / kind / (project_id or DEFAULT_PROJECT) / name


def path_project(path: Path) -> str | None:
    """The project whose output folder holds the resolved ``path`` (``<data or models>/<kind>/<project>/...``), or
    None for a path outside that layout (older outputs, uploads, anything else)."""
    from backend.core.platform.config import settings

    for root in (settings.DATA_STORAGE_PATH, settings.MODEL_STORAGE_PATH):
        base = Path(root).resolve()
        if path.is_relative_to(base):
            parts = path.relative_to(base).parts
            if len(parts) >= KIND_AND_PROJECT and PROJECT_ID_RE.fullmatch(parts[1]):
                return parts[1]
    return None
