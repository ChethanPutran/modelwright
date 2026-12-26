"""Saved comparisons as one JSON file each under ``root``; every read and write takes the caller's project.

Files, like recipes (D22: files stay files): a comparison is a small list of run ids, with no relations to query.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ID_PATTERN = re.compile(r"^cmp_[0-9a-f]{12}$")
MAX_RUNS = 5
MIN_RUNS = 2
MAX_NAME = 120


class ComparisonError(ValueError):
    """The comparison cannot be saved (the message says why)."""


class ComparisonNotFoundError(LookupError):
    """No such comparison in the project."""


class ComparisonStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, comparison_id: str) -> Path:
        if not ID_PATTERN.fullmatch(comparison_id):
            raise ComparisonNotFoundError(comparison_id)
        # The id is a fixed shape, and the file must still lie directly inside the store's folder.
        root = os.path.realpath(self.root)
        full = os.path.normpath(os.path.join(root, f"{comparison_id}.json"))
        if not full.startswith(root + os.sep):
            raise ComparisonNotFoundError(comparison_id)
        return Path(full)

    def create(
        self,
        project_id: str,
        name: str,
        kind: str,
        run_ids: list[str],
        actor: dict[str, Any] | None,
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        """Save two to five runs, or an experiment (which names its own runs) when ``experiment_id`` is given."""
        name = name.strip()
        if not name or len(name) > MAX_NAME:
            raise ComparisonError(f"A comparison needs a name of 1 to {MAX_NAME} characters")
        unique = list(dict.fromkeys(run_ids))
        if experiment_id is None and not MIN_RUNS <= len(unique) <= MAX_RUNS:
            raise ComparisonError(f"A comparison holds {MIN_RUNS} to {MAX_RUNS} different runs")
        comparison_id = f"cmp_{uuid.uuid4().hex[:12]}"
        record: dict[str, Any] = {
            "id": comparison_id,
            "project_id": project_id,
            "name": name,
            "kind": kind,
            "run_ids": unique,
            "experiment_id": experiment_id,
            "created_at": datetime.now(UTC).isoformat(),
            "created_by": actor,
        }
        with self._lock:
            path = self._path(comparison_id)
            tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
            tmp.replace(path)
        return record

    def list(self, project_id: str, kind: str | None = None) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        with self._lock:
            for path in self.root.glob("cmp_*.json"):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if record.get("project_id") == project_id and (kind is None or record.get("kind") == kind):
                    found.append(record)
        return sorted(found, key=lambda r: r.get("created_at", ""), reverse=True)

    def get(self, comparison_id: str, project_id: str) -> dict[str, Any]:
        try:
            record: dict[str, Any] = json.loads(self._path(comparison_id).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ComparisonNotFoundError(comparison_id) from exc
        if record.get("project_id") != project_id:
            raise ComparisonNotFoundError(comparison_id)
        return record

    def delete(self, comparison_id: str, project_id: str) -> None:
        with self._lock:
            self.get(comparison_id, project_id)
            self._path(comparison_id).unlink(missing_ok=True)
