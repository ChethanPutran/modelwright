"""Bundle import (d21 "Bundle", ISS-0085): upload and preview, then apply as a job.

1. ``create_import`` streams the upload to ``RUNTIME_PATH/bundles/imports/<import_id>/`` (size-capped), checks it
   (``archive.check``: safe entries, signature, hashes), compares its items with the project (``compare``) and stores
   the preview in ``bundle_imports``. The file is kept ``IMPORT_TTL_HOURS``; expired imports are removed on the next
   upload.
2. ``ImportJobs.start`` applies the chosen resolutions (``importer``) in a thread, as a job in the Jobs list
   (``job_type`` ``bundle_import``) with progress per item. Only a bundle whose signature and hashes hold is applied.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import shutil
import uuid
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy.exc import SQLAlchemyError

from backend.core.engines.datasets.store import DatasetError
from backend.core.features.bundles import archive, compare
from backend.core.features.bundles.archive import BundleImportError, Manifest
from backend.core.features.bundles.import_store import APPLIED, FAILED, ImportStore
from backend.core.features.bundles.importer import ApplyTarget, ImportItemError, Resolution, apply_item
from backend.core.features.bundles.service import SUFFIX, dataset_store, graph_store
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.platform.database.base import default_url

logger = logging.getLogger(__name__)

IMPORT_TTL_HOURS = 24
UPLOAD_NAME = "upload" + SUFFIX
WORK_DIR = "work"
CHUNK_BYTES = 1 << 20
JOB_TYPE = "bundle_import"
APPLY_THREADS = 1
# A bundle may carry several full datasets, so it may be larger than one dataset upload.
SIZE_FACTOR = 4


class ImportConflictError(RuntimeError):
    """The import cannot be applied now (already applied or applying, expired, or failed its checks)."""


class ImportRequestError(ValueError):
    """The apply request names items the import does not have."""


class Upload(Protocol):
    """The part of an uploaded file the service reads (FastAPI's UploadFile has it)."""

    async def read(self, size: int = -1) -> bytes: ...


def imports_root() -> Path:
    return Path(settings.RUNTIME_PATH) / "bundles" / "imports"


def stored_bundle(record: dict[str, Any]) -> Path:
    """The stored upload of an import; BundleImportError when its path is not inside the imports folder."""
    root = os.path.realpath(imports_root())
    real = os.path.realpath(str(record["file_path"]))
    if not real.startswith(root + os.sep):
        raise BundleImportError("The stored bundle is not inside the imports folder")
    return Path(real)


def max_bundle_bytes() -> int:
    return settings.MAX_UPLOAD_MB * 2**20 * SIZE_FACTOR


async def _receive(upload: Upload, path: Path) -> None:
    limit, size = max_bundle_bytes(), 0
    with path.open("wb") as out:
        while chunk := await upload.read(CHUNK_BYTES):
            size += len(chunk)
            if size > limit:
                raise BundleImportError(f"The bundle is larger than the {limit // 2**20} MB limit")
            out.write(chunk)
    if size == 0:
        raise BundleImportError("The upload is empty")


def _existing(project_id: str, manifest: Manifest) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The project's graphs (with their revision hashes) and datasets, when the bundle has items of that kind."""
    kinds = {item.kind for item in manifest.items}
    graphs: list[dict[str, Any]] = []
    if "model_graph" in kinds:
        store = graph_store()
        graphs = [
            {**g, "revision_hashes": {r["hash"] for r in store.revisions(g["id"])}} for g in store.list(project_id)
        ]
    datasets = dataset_store().list(project_id) if "dataset_version" in kinds else []
    return graphs, datasets


def _preview(
    path: Path,
    checked: archive.CheckedBundle,
    project_id: str,
    runs: dict[str, dict[str, Any] | None],
    discussion: tuple[int, int],
) -> dict[str, Any]:
    records = archive.read_records(path, checked.manifest)
    graphs, datasets = _existing(project_id, checked.manifest)
    return {
        "source_project_name": checked.manifest.project.name,
        "signature_valid": checked.signature_valid,
        "hashes_valid": checked.hashes_valid,
        "items": compare.preview_items(checked.manifest, records, project_id, graphs, datasets, runs, discussion),
    }


async def purge_expired(store: ImportStore) -> int:
    """Mark expired imports and remove their files; returns how many."""
    expired = await store.expire()
    for record in expired:
        shutil.rmtree(Path(record["file_path"]).parent, ignore_errors=True)
    return len(expired)


async def create_import(
    store: ImportStore,
    run_store: RunStore,
    upload: Upload,
    project_id: str,
    created_by_id: str,
    discussion: tuple[int, int] = (0, 0),
) -> dict[str, Any]:
    """Receive, check and preview an uploaded bundle; returns the BundleImportPreview shape. BundleImportError when
    the upload is not a readable bundle (nothing is kept then)."""
    await purge_expired(store)
    import_id = f"bi_{secrets.token_hex(6)}"
    folder = imports_root() / import_id
    folder.mkdir(parents=True)
    path = folder / UPLOAD_NAME
    try:
        await _receive(upload, path)
        checked = await asyncio.to_thread(archive.check, path, max_bundle_bytes())
        ids = [i.key.split(":", 1)[1] for i in checked.manifest.items if i.kind == "run_record"]
        runs = {execution_id: await run_store.get(execution_id) for execution_id in ids}
        preview = await asyncio.to_thread(_preview, path, checked, project_id, runs, discussion)
    except (BundleImportError, OSError, DatasetError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(exc, BundleImportError):
            raise
        raise BundleImportError(f"The bundle could not be read: {exc}") from exc
    now = datetime.now(UTC)
    record = {
        **preview,
        "import_id": import_id,
        "project_id": project_id,
        "file_path": str(path),
        "created_by_id": created_by_id,
        "created_at": now,
        "expires_at": now + timedelta(hours=IMPORT_TTL_HOURS),
    }
    await store.add(record)
    logger.info(
        "Bundle import %s previewed: %d item(s) from %r",
        import_id,
        len(preview["items"]),
        preview["source_project_name"],
    )
    return {
        k: record[k]
        for k in ("import_id", "source_project_name", "signature_valid", "hashes_valid", "items", "expires_at")
    }


def check_applicable(record: dict[str, Any], resolutions: Mapping[str, str], rename_to: Mapping[str, str]) -> None:
    """Raise ImportConflictError or ImportRequestError when the import cannot be applied as asked."""
    if record["status"] != "previewed":
        raise ImportConflictError(f"Bundle import {record['import_id']} is {record['status']}; upload the bundle again")
    if record["expires_at"] <= datetime.now(UTC):
        raise ImportConflictError(f"Bundle import {record['import_id']} has expired; upload the bundle again")
    if not record["signature_valid"]:
        raise ImportConflictError("The bundle's signature does not verify (another platform or a modified file)")
    if not record["hashes_valid"]:
        raise ImportConflictError("Some files of the bundle do not match their hashes (a damaged or modified file)")
    try:
        stored_bundle(record)
    except BundleImportError as exc:
        raise ImportConflictError(str(exc)) from exc
    keys = {item["key"] for item in record["items"]}
    unknown = sorted((set(resolutions) | set(rename_to)) - keys)
    if unknown:
        raise ImportRequestError(f"Unknown bundle item(s): {', '.join(unknown)}")


class ImportJobs:
    """Applies imports on a small thread pool. Each job runs its own event loop and stores (the request's loop may
    be gone by then), records its progress in the run store's job table and the import's final status."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=APPLY_THREADS, thread_name_prefix="bundle-import")
        self._jobs: dict[str, Future[None]] = {}

    def start(
        self,
        record: dict[str, Any],
        resolutions: dict[str, Resolution],
        rename_to: dict[str, str],
        author: dict[str, str],
        job_id: str,
        members: dict[str, str] | None = None,
    ) -> None:
        """Apply in the background; ``job_id`` was claimed on the import (ImportStore.claim). ``members`` are the
        project's people (id -> name), who keep the authorship of imported comments."""
        self._jobs[job_id] = self._pool.submit(
            asyncio.run, self._apply(record, resolutions, rename_to, author, job_id, members or {})
        )

    def wait(self, job_id: str) -> None:
        """Tests: wait for an apply to finish."""
        job = self._jobs.get(job_id)
        if job is not None:
            job.result()

    async def _apply(
        self,
        record: dict[str, Any],
        resolutions: dict[str, Resolution],
        rename_to: dict[str, str],
        author: dict[str, str],
        job_id: str,
        members: dict[str, str],
    ) -> None:
        url = default_url()
        run_store, store = RunStore(url), ImportStore(url)
        bundle = stored_bundle(record)
        job: dict[str, Any] = {
            "job_id": job_id,
            "job_type": JOB_TYPE,
            "type": JOB_TYPE,
            "name": f"Import bundle from {record['source_project_name']}",
            "status": "running",
            "progress": 0.0,
            "project_id": record["project_id"],
            "user_id": author.get("id"),
            "created_at": datetime.now(UTC).isoformat(),
            "started_at": datetime.now(UTC).isoformat(),
            "error": None,
        }
        counts = {"imported": 0, "skipped": 0, "failed": 0}
        errors: list[str] = []
        try:
            await run_store.save_jobs([job])
            checked = await asyncio.to_thread(archive.check, bundle, max_bundle_bytes())
            if not (checked.signature_valid and checked.hashes_valid):
                raise BundleImportError("The stored bundle no longer verifies (signature or hashes); upload it again")
            manifest = checked.manifest
            records = await asyncio.to_thread(archive.read_records, bundle, manifest)
            statuses = {item["key"]: item for item in record["items"]}
            target = ApplyTarget(
                record["project_id"], author, bundle, bundle.parent / WORK_DIR, run_store, members=members
            )
            for index, item in enumerate(manifest.items, start=1):
                preview = statuses[item.key]
                resolution = resolutions.get(item.key) or preview["default_resolution"]
                try:
                    outcome = await apply_item(
                        item, records[item.key], preview["status"], resolution, rename_to.get(item.key), target
                    )
                    counts[outcome] += 1
                except (ImportItemError, BundleImportError, DatasetError, OSError) as exc:
                    logger.warning("Bundle import %s: %s failed: %s", record["import_id"], item.key, exc)
                    counts["failed"] += 1
                    errors.append(str(exc))
                job["progress"] = index / len(manifest.items)
                await run_store.save_jobs([job])
            job["status"] = "completed"
            errors.extend(target.notes)
        except (BundleImportError, OSError, SQLAlchemyError, ValueError) as exc:
            logger.exception("Bundle import %s failed", record["import_id"])
            job["status"], job["error"] = "failed", str(exc)
        finally:
            shutil.rmtree(bundle.parent / WORK_DIR, ignore_errors=True)
            job["completed_at"] = datetime.now(UTC).isoformat()
            job["metrics"] = counts
            job["summary"] = (
                f"{counts['imported']} imported, {counts['skipped']} skipped, {counts['failed']} failed"
                + (": " + "; ".join(errors) if errors else "")
            )
            try:
                await run_store.save_jobs([job])
                await store.set_status(record["import_id"], APPLIED if job["status"] == "completed" else FAILED)
            finally:
                await run_store.close()
                await store.close()
                self._jobs.pop(job_id, None)


def new_job_id() -> str:
    return str(uuid.uuid4())


jobs = ImportJobs()
