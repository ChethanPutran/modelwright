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
from backend.core.features.data_sources import connectors, hub, image_folder
from backend.core.platform.job_progress import JobProgress

logger = logging.getLogger(__name__)

STAGING = ".imports"
DOWNLOAD_SHARE, CONVERT_SHARE = 90.0, 8.0  # progress of downloading, then of writing images


def _as_image_folder(
    files: list[hub.ParquetFile], downloaded: list[Path], staging: Path, folder_name: str, progress: JobProgress
) -> dict[str, Any] | None:
    """Replace the staged Parquet folder by an image folder when the files have an image column; returns its counts
    (None: a table dataset, left as it is)."""
    import pyarrow.parquet as pq

    columns = image_folder.image_columns(pq.read_schema(downloaded[0]))
    if columns is None:
        return None
    images = f"{folder_name}.images"

    def check(done: int, total: int) -> None:
        progress.update(DOWNLOAD_SHARE + CONVERT_SHARE * done / max(total, 1), f"Writing images ({done:,}/{total:,})")

    counts = image_folder.write_image_folder(
        [(f.split, path) for f, path in zip(files, downloaded, strict=True)], columns, staging / images, check
    )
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
) -> dict[str, Any]:
    """Download and store the dataset; returns the new dataset's metadata (with ``version``)."""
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
            _as_image_folder, files, downloaded, staging, folder_name, progress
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
