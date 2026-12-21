"""Project bundles (d21 "Bundle"): what an export of a project contains, and building the signed ``.mwbundle``.

A bundle is a zip archive with ``manifest.json`` (the project, and every item with its kind, files and SHA-256),
``signature.json`` (HMAC-SHA256 of the manifest with a key derived from the platform's secrets key) and the items'
files. Items are the project's model graphs (working copy and metadata), dataset uploads (metadata only, or the
files too) and run records (the stored run snapshot). Secrets are never included. Exports are kept under
``RUNTIME_PATH/bundles/<export_id>/`` with an ``export.json`` record and are built off the event loop.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.engines.datasets.store import DatasetError, DatasetStore
from backend.core.engines.model_studio.store import GraphNotFoundError, ModelGraphStore
from backend.core.platform.config import settings
from backend.core.tenancy.secrets.crypto import key_id, master_key

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "modelwright.bundle/1"
SUFFIX = ".mwbundle"
EXPORT_ID = re.compile(r"^bx_[0-9a-f]{6,32}$")
SIGNING_CONTEXT = b"modelwright-bundle-signing"
GROUP_LABELS = {
    "model_graph": "Model graphs",
    "dataset_version": "Dataset versions",
    "run_record": "Run records",
    "comments": "Notes and comments",
}
WHOLE_GROUPS = ("comments",)  # exported as one piece: no per-item choice
DATASET_OPTIONS = [{"id": "full", "label": "Full data"}, {"id": "metadata_only", "label": "Metadata only"}]
EXCLUDED = [
    "Secrets are never included",
    "Training recipes and models are not bundled yet: the platform has no separate store for them",
]
BUILD_THREADS = 2
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class BundleError(ValueError):
    """A bundle request that cannot be honoured (unknown export, bad item choice)."""


class BundleNotReadyError(BundleError):
    """The export is still building or failed, so there is no file to download."""


@dataclass
class BundleSource:
    """One exportable item and where its content comes from."""

    key: str
    kind: str
    id: str
    label: str
    size_bytes: int
    payload: dict[str, Any]
    files: list[Path] = field(default_factory=list)
    file_root: Path | None = None
    options: list[dict[str, str]] = field(default_factory=list)
    option: str | None = None


def _tree_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def graph_store() -> ModelGraphStore:
    return ModelGraphStore(Path(settings.MODEL_STORAGE_PATH) / "graphs")


def dataset_store() -> DatasetStore:
    return DatasetStore(Path(settings.DATA_STORAGE_PATH) / "uploads", settings.MAX_UPLOAD_MB * 2**20)


def collect(
    project_id: str, runs: list[dict[str, Any]], discussion: dict[str, Any] | None = None
) -> list[BundleSource]:
    """Everything the project has that a bundle can carry; ``runs`` are the project's stored run snapshots and
    ``discussion`` its notes and comments (``discussion.export_payload``)."""
    sources: list[BundleSource] = []
    graphs = graph_store()
    for summary in graphs.list(project_id):
        try:
            graph = graphs.get(summary["id"])
        except GraphNotFoundError as exc:
            logger.warning("Skipping model graph %s in the bundle preview: %s", summary["id"], exc)
            continue
        payload = {**graph}
        revision = (summary.get("revision") or "").split(":")[-1][:8]
        sources.append(
            BundleSource(
                key=f"model_graph:{summary['id']}",
                kind="model_graph",
                id=summary["id"],
                label=f"{summary['name']} · rev {summary['revision_count']}" + (f" ({revision})" if revision else ""),
                size_bytes=len(json.dumps(payload).encode()),
                payload=payload,
            )
        )
    for meta in dataset_store().list(project_id):
        path = Path(str(meta.get("path") or ""))
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else []
        sources.append(
            BundleSource(
                key=f"dataset_version:{meta['id']}",
                kind="dataset_version",
                id=meta["id"],
                label=f"{meta.get('name')}@{meta.get('version', 'v1')}",
                size_bytes=int(meta.get("size_bytes") or 0),
                payload=meta,
                files=files,
                file_root=path if path.is_dir() else path.parent,
                options=DATASET_OPTIONS,
                option="metadata_only",
            )
        )
    for run in runs:
        execution_id = str(run.get("execution_id"))
        number = run.get("run_number")
        name = run.get("pipeline_name") or "run"
        sources.append(
            BundleSource(
                key=f"run_record:{execution_id}",
                kind="run_record",
                id=execution_id,
                label=f"Run #{number} · {name}" if number else f"{name} · {execution_id[:8]}",
                size_bytes=len(json.dumps(run, default=str).encode()),
                payload=run,
            )
        )
    if discussion and (discussion["notes"] or discussion["comments"]):
        sources.append(
            BundleSource(
                key="comments:project",
                kind="comments",
                id="project",
                label=f"{len(discussion['notes'])} note(s), {len(discussion['comments'])} comment(s)",
                size_bytes=len(json.dumps(discussion, default=str).encode()),
                payload=discussion,
            )
        )
    return sources


def default_file_name(project_name: str) -> str:
    stem = _SAFE_NAME.sub("-", project_name.strip().lower()).strip("-") or "project"
    return stem + SUFFIX


def _item_size(source: BundleSource, option: str | None) -> int:
    if source.kind == "dataset_version" and option == "metadata_only":
        return len(json.dumps(source.payload).encode())
    return source.size_bytes


def preview(project_id: str, project_name: str, sources: list[BundleSource]) -> dict[str, Any]:
    """The BundleExportPreview shape: groups with their items, default choices and sizes."""
    groups = []
    for kind, label in GROUP_LABELS.items():
        items: list[dict[str, Any]] = [
            {
                "key": s.key,
                "kind": s.kind,
                "id": s.id,
                "label": s.label,
                "size_bytes": _item_size(s, s.option) if s.options else s.size_bytes,
                "included": True,
                "options": s.options,
                "option": s.option,
            }
            for s in sources
            if s.kind == kind
        ]
        size = sum(int(i["size_bytes"]) for i in items)
        whole = kind in WHOLE_GROUPS
        groups.append(
            {
                "kind": kind,
                "label": label,
                "count": None if whole else len(items),
                "size_bytes": size,
                "included": True,
                "items": [] if whole else items,
            }
        )
    return {
        "project_id": project_id,
        "file_name": default_file_name(project_name),
        "groups": groups,
        "excluded": EXCLUDED,
        "total_size_bytes": sum(g["size_bytes"] for g in groups),
    }


def choose(sources: list[BundleSource], groups: list[str], items: list[dict[str, Any]]) -> list[BundleSource]:
    """The sources an export request selects: whole groups, then per-item overrides (included, option)."""
    by_key = {s.key: s for s in sources}
    unknown = [i["key"] for i in items if i["key"] not in by_key]
    if unknown:
        raise BundleError(f"Unknown bundle item(s): {', '.join(unknown)}")
    chosen = {s.key: s.kind in groups for s in sources}
    options = {s.key: s.option for s in sources}
    for item in items:
        source = by_key[item["key"]]
        chosen[item["key"]] = bool(item["included"])
        if item.get("option") is not None:
            if item["option"] not in {o["id"] for o in source.options}:
                raise BundleError(f"{item['key']} has no option {item['option']!r}")
            options[item["key"]] = item["option"]
    selected = []
    for source in sources:
        if chosen[source.key]:
            source.option = options[source.key]
            selected.append(source)
    return selected


def signing_key() -> bytes:
    return hmac.new(master_key(), SIGNING_CONTEXT, hashlib.sha256).digest()


def sign(manifest: bytes) -> dict[str, str]:
    key = signing_key()
    return {
        "algorithm": "HMAC-SHA256",
        "key_id": key_id(key),
        "signature": hmac.new(key, manifest, hashlib.sha256).hexdigest(),
    }


def build(path: Path, project: dict[str, str], sources: list[BundleSource]) -> tuple[int, str]:
    """Write the bundle file (blocking; run in a thread). Returns (size in bytes, SHA-256 of the file)."""
    entries = []
    tmp = path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            base = f"items/{source.kind}/{source.id}"
            written: list[dict[str, Any]] = []
            record = json.dumps(source.payload, indent=2, default=str).encode()
            archive.writestr(f"{base}/record.json", record)
            written.append({"path": f"{base}/record.json", "sha256": hashlib.sha256(record).hexdigest()})
            if source.kind == "dataset_version" and source.option == "full":
                for file in source.files:
                    relative = file.relative_to(source.file_root) if source.file_root else Path(file.name)
                    name = f"{base}/files/{relative.as_posix()}"
                    digest = hashlib.sha256()
                    with file.open("rb") as handle, archive.open(name, "w") as out:
                        for chunk in iter(lambda: handle.read(1 << 20), b""):
                            digest.update(chunk)
                            out.write(chunk)
                    written.append({"path": name, "sha256": digest.hexdigest()})
            entries.append(
                {
                    "key": source.key,
                    "kind": source.kind,
                    "label": source.label,
                    "option": source.option,
                    "files": written,
                }
            )
        manifest = json.dumps(
            {
                "format": BUNDLE_FORMAT,
                "project": project,
                "created_at": datetime.now(UTC).isoformat(),
                "items": entries,
            },
            indent=2,
        ).encode()
        archive.writestr("manifest.json", manifest)
        archive.writestr("signature.json", json.dumps(sign(manifest), indent=2))
    tmp.replace(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return path.stat().st_size, digest.hexdigest()


class BundleExports:
    """Export records and files under RUNTIME_PATH/bundles. Builds run on a small thread pool, off the event loop
    and independent of any one request's loop."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=BUILD_THREADS, thread_name_prefix="bundle-export")
        self._builds: dict[str, Future[None]] = {}

    @staticmethod
    def root() -> Path:
        return Path(settings.RUNTIME_PATH) / "bundles"

    def _dir(self, export_id: str) -> Path:
        """The folder of an existing export. It is looked up among the folders on disk, so the request's id is only
        compared with names and never becomes part of a path."""
        root = self.root()
        if EXPORT_ID.match(export_id) and root.is_dir():
            for entry in root.iterdir():
                if entry.name == export_id and entry.is_dir():
                    return entry
        raise BundleError(f"No bundle export {export_id!r}")

    def _save(self, record: dict[str, Any]) -> None:
        folder = self.root() / record["id"]  # an id this service generated, never a request value
        folder.mkdir(parents=True, exist_ok=True)
        # Written beside it and renamed over it: a status poll reads the record while the export thread saves it, and
        # an in-place write is empty for a moment (ISS-0515).
        temporary = folder / f"export.json.{secrets.token_hex(4)}.tmp"
        temporary.write_text(json.dumps(record, indent=2, default=str))
        os.replace(temporary, folder / "export.json")

    def get(self, export_id: str, project_id: str) -> dict[str, Any]:
        """The export record; BundleError when it is unknown or belongs to another project."""
        file = self._dir(export_id) / "export.json"
        if not file.is_file():
            raise BundleError(f"No bundle export {export_id!r}")
        record: dict[str, Any] = json.loads(file.read_text())
        if record["project_id"] != project_id:
            raise BundleError(f"No bundle export {export_id!r}")
        return record

    def file(self, export_id: str, project_id: str) -> tuple[Path, str]:
        record = self.get(export_id, project_id)
        if record["status"] != "ready":
            raise BundleNotReadyError(f"Bundle export {export_id} is {record['status']}, not ready")
        return self._dir(export_id) / record["file_name"], record["file_name"]

    def start(
        self, project: dict[str, str], file_name: str, created_by: dict[str, str], sources: list[BundleSource]
    ) -> dict[str, Any]:
        """Record the export as building and build it in a thread; returns the record."""
        name = _SAFE_NAME.sub("-", file_name).strip("-") or "project"
        name = name if name.endswith(SUFFIX) else name + SUFFIX
        export_id = f"bx_{secrets.token_hex(6)}"
        record: dict[str, Any] = {
            "id": export_id,
            "project_id": project["id"],
            "status": "building",
            "file_name": name,
            "size_bytes": None,
            "sha256": None,
            "created_at": datetime.now(UTC).isoformat(),
            "created_by": created_by,
            "error": None,
        }
        self._save(record)
        self._builds[export_id] = self._pool.submit(self._build, dict(record), project, sources)
        return record

    def _build(self, record: dict[str, Any], project: dict[str, str], sources: list[BundleSource]) -> None:
        try:
            size, digest = build(self._dir(record["id"]) / record["file_name"], project, sources)
            record.update(status="ready", size_bytes=size, sha256=digest)
            logger.info("Bundle %s built: %d item(s), %d bytes", record["id"], len(sources), size)
        except (OSError, DatasetError, zipfile.BadZipFile, ValueError, RuntimeError) as exc:
            logger.exception("Bundle %s failed", record["id"])
            record.update(status="failed", error=str(exc))
        finally:
            self._save(record)
            self._builds.pop(record["id"], None)

    def wait(self, export_id: str) -> None:
        """Tests: wait for an export's build to finish."""
        build_future = self._builds.get(export_id)
        if build_future is not None:
            build_future.result()


exports = BundleExports()
