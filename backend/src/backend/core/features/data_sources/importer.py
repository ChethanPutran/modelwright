"""Importing a Hugging Face dataset into ``core/engines/datasets``: the Parquet files of one config and the chosen splits.

The files the dataset viewer lists are downloaded through the polite HTTP client into a staging folder, then stored
with ``DatasetStore.create`` (a new dataset, or the next version of the project's dataset with that name): as a table
dataset ``<name>/<split>/<file>.parquet``, or, when the files have an image column, as an image folder
``<name>/<class>/<image>`` with ``manifest.csv`` (``image_folder.py``). The upload size cap applies before anything is
downloaded. Progress is the share of bytes downloaded; a stopped job removes its staging folder.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path
from typing import Any

from backend.core.engines.datasets.store import DatasetStore, DatasetTooLargeError, safe_filename
from backend.core.features.data_sources import connectors, hub, image_folder, image_text, storage_browser
from backend.core.features.data_sources.models import DataSourceError
from backend.core.platform.job_progress import JobProgress

logger = logging.getLogger(__name__)

STAGING = ".imports"
MAX_STORAGE_FILES = 20_000  # files one storage import may hold
PROGRESS_STEP_BYTES = 8 << 20  # progress is reported about every 8 MB
DOWNLOAD_SHARE, CONVERT_SHARE = 90.0, 8.0  # progress of downloading, then of writing images


def _as_image_folder(
    files: list[hub.ParquetFile],
    downloaded: list[Path],
    staging: Path,
    folder_name: str,
    progress: JobProgress,
    ref: str = "",
    caption_column: str | None = None,
    license_id: str | None = None,
) -> dict[str, Any] | None:
    """Replace the staged Parquet folder by an image folder (or, with ``caption_column``, an image-text dataset) when
    the files have an image column; returns its counts (None: a table dataset, left as it is)."""
    import pyarrow.parquet as pq

    columns = image_folder.image_columns(pq.read_schema(downloaded[0]))
    if columns is None:
        if caption_column:
            raise DataSourceError(f"{ref} has no image column, so it cannot be imported with captions")
        return None
    images = f"{folder_name}.images"

    def check(done: int, total: int) -> None:
        progress.update(DOWNLOAD_SHARE + CONVERT_SHARE * done / max(total, 1), f"Writing images ({done:,}/{total:,})")

    pairs = [(f.split, path) for f, path in zip(files, downloaded, strict=True)]
    try:
        if caption_column:
            counts = image_text.write_image_text(
                pairs, caption_column, staging / images, check, source=f"huggingface:{ref}", license_id=license_id
            )
        else:
            counts = image_folder.write_image_folder(pairs, columns, staging / images, check)
    except image_folder.ImageImportError as exc:
        raise DataSourceError(str(exc)) from exc
    shutil.rmtree(staging / folder_name, ignore_errors=True)
    shutil.move(str(staging / images), str(staging / folder_name))
    return counts


async def import_dataset(
    http: hub.HubHttp,
    store: DatasetStore,
    ref: str,
    config: str | None,
    splits: list[str],
    name: str,
    project_id: str,
    progress: JobProgress,
    caption_column: str | None = None,
    license_id: str | None = None,
) -> dict[str, Any]:
    """Download and store the dataset; returns the new dataset's metadata (with ``version``). With
    ``caption_column`` an image column is stored with its captions as an ``image_text`` dataset."""
    files = await hub.parquet_files(http, ref, config, splits)
    total = sum(f.size for f in files)
    if total > store.max_bytes:
        raise DatasetTooLargeError(
            f"{ref} is {total / 2**20:.0f} MB of Parquet files; the dataset limit is {store.max_bytes // 2**20} MB"
        )
    staging = store.root / STAGING / progress.job_id
    folder_name = safe_filename(Path(name).stem or name)
    try:
        done_before = 0
        downloaded: list[Path] = []
        for index, f in enumerate(files, start=1):
            target = staging / folder_name / safe_filename(f.split) / safe_filename(f.filename)
            downloaded.append(target)
            base = done_before

            async def on_progress(done: int, _total: int | None, base: int = base, index: int = index) -> None:
                if base + done > store.max_bytes:  # the listed sizes were wrong: stop mid-file
                    raise DatasetTooLargeError(f"The download grew past the {store.max_bytes // 2**20} MB limit")
                share = (base + done) / total if total else index / len(files)
                progress.update(
                    DOWNLOAD_SHARE * share, f"Downloading file {index}/{len(files)} ({(base + done) / 2**20:.0f} MB)"
                )

            progress.update(
                DOWNLOAD_SHARE * done_before / total if total else 0.0, f"Downloading file {index}/{len(files)}"
            )
            await http.download(f.url, target, on_progress)
            done_before += target.stat().st_size
            if done_before > store.max_bytes:
                raise DatasetTooLargeError(f"The download grew past the {store.max_bytes // 2**20} MB limit")
        images = await asyncio.to_thread(
            _as_image_folder, files, downloaded, staging, folder_name, progress, ref, caption_column, license_id
        )
        progress.update(DOWNLOAD_SHARE + CONVERT_SHARE, "Storing the dataset")

        def build(folder: Path) -> Path:
            return Path(shutil.move(str(staging / folder_name), str(folder / folder_name)))

        provenance = {
            "imported_from": {
                "provider": "huggingface",
                "ref": ref,
                "config": files[0].config,
                "splits": sorted({f.split for f in files}),
                **({"images": images} if images else {}),
            }
        }
        meta = await asyncio.to_thread(store.create, name, project_id, build, provenance)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    logger.info("Imported %s (%s) as dataset %s %s", ref, files[0].config, meta["id"], meta.get("version"))
    return meta


async def import_with_connector(
    connector: connectors.DatasetConnector,
    store: DatasetStore,
    provider_id: str,
    ref: str,
    name: str,
    project_id: str,
    progress: JobProgress,
) -> dict[str, Any]:
    """Fetch a dataset of a Kaggle, OpenML or torchvision connector into staging and store it; returns the new
    dataset's metadata. The size cap is checked as the connector reports bytes; a stopped job removes its staging."""
    ref = connector.check_ref(ref)
    staging = store.root / STAGING / progress.job_id
    folder_name = safe_filename(Path(name).stem or name)

    def check(done: int) -> None:
        if done > store.max_bytes:
            raise DatasetTooLargeError(f"{ref} is over the {store.max_bytes // 2**20} MB dataset limit")
        progress.update(min(DOWNLOAD_SHARE, DOWNLOAD_SHARE * done / store.max_bytes), f"Fetched {done / 2**20:.0f} MB")

    try:
        progress.update(0.0, f"Fetching {ref} from {provider_id}")
        extra = await asyncio.to_thread(connector.fetch, ref, staging / folder_name, staging / ".scratch", check)
        progress.update(DOWNLOAD_SHARE + CONVERT_SHARE, "Storing the dataset")

        def build(folder: Path) -> Path:
            return Path(shutil.move(str(staging / folder_name), str(folder / folder_name)))

        provenance = {"imported_from": {"provider": provider_id, "ref": ref, **extra}}
        meta = await asyncio.to_thread(store.create, name, project_id, build, provenance)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    logger.info("Imported %s from %s as dataset %s %s", ref, provider_id, meta["id"], meta.get("version"))
    return meta


def _expand(
    source: storage_browser.StorageSource, paths: list[str], max_bytes: int, progress: JobProgress
) -> dict[str, int]:
    """Every file the selection holds, by relative path with its size; refuses a selection over the file-count or size
    cap before anything is downloaded."""
    files: dict[str, int] = {}
    total = 0
    for path in paths:
        for rel, size in source.walk(path):
            if rel in files:
                continue
            progress.check()
            files[rel] = size
            total += size
            if len(files) > MAX_STORAGE_FILES:
                raise DataSourceError(
                    f"The selection holds more than {MAX_STORAGE_FILES:,} files; pick a smaller folder"
                )
            if total > max_bytes:
                raise DatasetTooLargeError(
                    f"The selection is over the dataset limit of {max_bytes // 2**20} MB; pick fewer files or a smaller folder"
                )
            if len(files) % 500 == 0:
                progress.update(0.0, f"Listing the selection ({len(files):,} files)")
    return files


def _staged_target(root: Path, rel: str) -> Path:
    target = root.joinpath(*(safe_filename(part) for part in rel.split("/")))
    if not target.resolve().is_relative_to(root.resolve()):
        raise DataSourceError(f"{rel} would be written outside the dataset's folder")
    return target


def _download_all(
    source: storage_browser.StorageSource, files: dict[str, int], root: Path, max_bytes: int, progress: JobProgress
) -> None:
    total = sum(files.values())
    done = 0
    reported = 0

    def on_chunk(size: int) -> None:
        nonlocal done, reported
        progress.check()
        done += size
        if done > max_bytes:  # the listed sizes were wrong: stop mid-file
            raise DatasetTooLargeError(f"The download grew past the {max_bytes // 2**20} MB limit")
        if done - reported >= PROGRESS_STEP_BYTES:
            reported = done
            progress.update(
                DOWNLOAD_SHARE * done / max(total, 1), f"Downloaded {done / 2**20:.0f} of {total / 2**20:.0f} MB"
            )

    for index, rel in enumerate(files, start=1):
        target = _staged_target(root, rel)
        if target.exists():
            raise DataSourceError(f"Two selected files would be stored as {target.name}; rename one at the source")
        progress.update(DOWNLOAD_SHARE * done / max(total, 1), f"Downloading file {index:,} of {len(files):,}")
        source.read(rel, target, on_chunk)


async def import_from_storage(
    source: storage_browser.StorageSource,
    store: DatasetStore,
    provider_id: str,
    root_uri: str,
    paths: list[str],
    name: str,
    project_id: str,
    progress: JobProgress,
) -> dict[str, Any]:
    """Copy the files and folders picked on a storage connection into a dataset (a new one, or the next version of the
    one called ``name``). Folders keep their layout below the connection's root; a single picked file becomes a
    one-file dataset. The size and file-count caps are checked on the listing, before any download; a stopped or
    failed job removes its staging folder."""
    staging = store.root / STAGING / progress.job_id
    folder_name = safe_filename(Path(name).stem or name)
    try:
        progress.update(0.0, "Listing the selection")
        files = await asyncio.to_thread(_expand, source, paths, store.max_bytes, progress)
        if not files:
            raise DataSourceError("The selection holds no files")
        await asyncio.to_thread(_download_all, source, files, staging / folder_name, store.max_bytes, progress)
        progress.update(DOWNLOAD_SHARE, "Storing the dataset")

        single = _staged_target(staging / folder_name, next(iter(files))) if len(files) == 1 else None

        def build(folder: Path) -> Path:
            if single is not None:  # one file: the dataset is that file, as an upload of it would be
                return Path(shutil.move(str(single), str(folder / single.name)))
            return Path(shutil.move(str(staging / folder_name), str(folder / folder_name)))

        provenance = {
            "imported_from": {
                "provider": provider_id,
                "ref": root_uri,
                "paths": paths[:50],
                "files": len(files),
                "bytes": sum(files.values()),
            }
        }
        meta = await asyncio.to_thread(store.create, name, project_id, build, provenance)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    logger.info("Imported %d file(s) from %s as dataset %s %s", len(files), root_uri, meta["id"], meta.get("version"))
    return meta
