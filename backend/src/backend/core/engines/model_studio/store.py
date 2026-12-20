"""File-backed model-graph store.

Layout under ``<MODEL_STORAGE_PATH>/graphs/<graph id>/``:

- ``meta.json``: id, name, created/updated times, the current revision hash and the revision history;
- ``working.json``: the working copy, including the layout (moving nodes does not create a revision);
- ``revisions/<hash>.json``: immutable revisions keyed by content hash.

d16 moves this to Postgres and object storage (ISS-0004); the interface (create, get, save, list, revisions) stays.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.tenancy.projects import DEFAULT_PROJECT, project_of

logger = logging.getLogger(__name__)

GRAPH_ID_PATTERN = re.compile(r"^mg_[0-9a-f]{12}$")
HASH_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


class GraphNotFoundError(LookupError):
    pass


class GraphConflictError(RuntimeError):
    """The graph was saved by someone else since the caller loaded it (``base_revision`` is not the stored one)."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ModelGraphStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _dir(self, graph_id: str) -> Path:
        if not GRAPH_ID_PATTERN.match(graph_id):
            raise GraphNotFoundError(f"Invalid model graph id '{graph_id}'")
        path = self.root / graph_id
        if not (path / "meta.json").exists():
            raise GraphNotFoundError(f"Model graph '{graph_id}' not found")
        return path

    def path(self, graph_id: str) -> Path:
        """The folder of an existing graph (raises GraphNotFoundError), for data kept next to it (comments)."""
        return self._dir(graph_id)

    @staticmethod
    def _write(path: Path, data: Any) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
        tmp.replace(path)

    def create(
        self, package: ModelPackage, project_id: str = DEFAULT_PROJECT, author: dict[str, str] | None = None
    ) -> dict[str, Any]:
        graph_id = f"mg_{uuid.uuid4().hex[:12]}"
        path = self.root / graph_id
        (path / "revisions").mkdir(parents=True)
        package = package.model_copy(update={"id": graph_id})
        meta: dict[str, Any] = {
            "id": graph_id,
            "name": package.name,
            "project_id": project_id,
            "created_at": _now(),
            "updated_at": _now(),
            "revision": None,
            "revisions": [],
        }
        self._write(path / "meta.json", meta)
        return self.save(graph_id, package, author)

    def save(
        self,
        graph_id: str,
        package: ModelPackage,
        author: dict[str, str] | None = None,
        base_revision: str | None = None,
    ) -> dict[str, Any]:
        """Store the working copy; add a revision when the semantic content changed (``author``: {id, name}).

        With ``base_revision`` (the revision the caller edited), a graph that moved on is refused with
        ``GraphConflictError`` instead of being overwritten."""
        path = self._dir(graph_id)
        meta = json.loads((path / "meta.json").read_text())
        if base_revision is not None and base_revision != meta["revision"]:
            raise GraphConflictError(
                f"The graph was saved by someone else (revision {meta['revision'][:19]}, yours {base_revision[:19]}); "
                "reload it and apply your change again"
            )
        package = package.model_copy(update={"id": graph_id})
        digest = content_hash(package)
        data = package.model_dump(mode="json")
        self._write(path / "working.json", data)
        created = False
        if meta["revision"] != digest:
            revision_file = path / "revisions" / f"{digest.split(':', 1)[1]}.json"
            if not revision_file.exists():
                self._write(revision_file, data)
            entry: dict[str, Any] = {"hash": digest, "created_at": _now(), "parent": meta["revision"]}
            if author:
                entry["author"] = author
            meta["revisions"].append(entry)
            meta["revision"] = digest
            created = True
        meta["name"] = package.name
        meta["updated_at"] = _now()
        self._write(path / "meta.json", meta)
        return {**self._summary(meta), "new_revision": created}

    def save_working(self, graph_id: str, package: dict[str, Any]) -> None:
        """Write the working copy only (live co-editing between its debounced revisions, ISS-0121)."""
        path = self._dir(graph_id)
        self._write(path / "working.json", {**package, "id": graph_id})

    def get(self, graph_id: str) -> dict[str, Any]:
        path = self._dir(graph_id)
        meta = json.loads((path / "meta.json").read_text())
        return {**self._summary(meta), "package": json.loads((path / "working.json").read_text())}

    def revision(self, graph_id: str, digest: str) -> dict[str, Any]:
        path = self._dir(graph_id)
        if not HASH_PATTERN.match(digest):
            raise GraphNotFoundError(f"Invalid revision '{digest}'")
        file = path / "revisions" / f"{digest.split(':', 1)[1]}.json"
        if not file.exists():
            raise GraphNotFoundError(f"Revision {digest} of '{graph_id}' not found")
        data: dict[str, Any] = json.loads(file.read_text())
        return data

    def revisions(self, graph_id: str) -> list[dict[str, Any]]:
        """The revision history, newest first; ``number`` is the 1-based position ('rev 3')."""
        meta = json.loads((self._dir(graph_id) / "meta.json").read_text())
        return [{**entry, "number": i + 1} for i, entry in reversed(list(enumerate(meta["revisions"])))]

    def revision_entry(self, graph_id: str, digest: str) -> dict[str, Any]:
        """The history entry of a revision (its latest, when the same content was saved again later)."""
        for entry in self.revisions(graph_id):
            if entry["hash"] == digest:
                return entry
        raise GraphNotFoundError(f"Revision {digest} of '{graph_id}' not found")

    def project(self, graph_id: str) -> str:
        """The project a graph belongs to (raises GraphNotFoundError for an unknown graph)."""
        return project_of(json.loads((self._dir(graph_id) / "meta.json").read_text()))

    def list(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """Graph summaries, newest first; ``project_id`` keeps one project's."""
        if not self.root.exists():
            return []
        items = []
        for meta_file in self.root.glob("mg_*/meta.json"):
            try:
                items.append(self._summary(json.loads(meta_file.read_text())))
            except (OSError, json.JSONDecodeError, KeyError) as exc:
                logger.warning("Skipping unreadable model graph %s: %s", meta_file.parent.name, exc)
        if project_id is not None:
            items = [i for i in items if i["project_id"] == project_id]
        return sorted(items, key=lambda m: m["updated_at"], reverse=True)

    def delete(self, graph_id: str) -> None:
        shutil.rmtree(self._dir(graph_id))

    @staticmethod
    def _summary(meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": meta["id"],
            "name": meta["name"],
            "project_id": project_of(meta),
            "created_at": meta["created_at"],
            "updated_at": meta["updated_at"],
            "revision": meta["revision"],
            "revision_count": len(meta["revisions"]),
        }
