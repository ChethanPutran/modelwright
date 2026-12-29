"""Uploaded datasets: stream an upload to disk, list, describe and delete (core/engines/datasets/store.py)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

from starlette.concurrency import run_in_threadpool

from backend.core.engines.datasets import eda as eda_charts
from backend.core.engines.datasets import episode_sets, explorer
from backend.core.engines.datasets import profile as profiler
from backend.core.engines.datasets.store import DatasetError, DatasetStore
from backend.core.engines.datasets.variants import Variant
from backend.core.pipeline.engine.artifact_files import describe
from backend.core.platform.config import settings
from backend.core.tenancy.projects import DEFAULT_PROJECT, project_of

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1 << 20
# The explorer's list answers (``list`` is a method name in the class, so the builtin is named here).
Records = list[dict[str, Any]]


class AsyncReadable(Protocol):
    filename: str | None

    async def read(self, size: int = -1) -> bytes: ...


class DatasetController:
    def __init__(self, store: DatasetStore | None = None) -> None:
        self.store = store or DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)

    async def upload(self, file: AsyncReadable, project_id: str = DEFAULT_PROJECT) -> dict[str, Any]:
        """Stream ``file`` into the store in 1 MB chunks; disk writes and unzipping run off the event loop."""
        writer = await run_in_threadpool(self.store.writer, file.filename or "", project_id)
        try:
            while chunk := await file.read(CHUNK_BYTES):
                await run_in_threadpool(writer.write, chunk)
        except BaseException:
            writer.abort()
            raise
        meta = await run_in_threadpool(writer.finish)
        logger.info("Stored dataset %s (%s, %d bytes)", meta["id"], meta["kind"], meta["size_bytes"])
        return meta

    async def list(self, project_id: str | None = None) -> list[dict[str, Any]]:
        return await run_in_threadpool(self.store.list, project_id)

    async def _get(self, dataset_id: str, project_id: str | None) -> dict[str, Any]:
        """The dataset's metadata; with ``project_id``, one of another project is reported as unknown (ISS-0045)."""
        meta = await run_in_threadpool(self.store.get, dataset_id)
        if project_id is not None and project_of(meta) != project_id:
            raise DatasetError(f"Unknown dataset {dataset_id!r}")
        return meta

    async def meta(self, dataset_id: str, project_id: str | None = None) -> dict[str, Any]:
        """The dataset's metadata; DatasetError unless it exists (in the project)."""
        return await self._get(dataset_id, project_id)

    async def require(self, dataset_id: str, project_id: str | None = None) -> None:
        """DatasetError unless the dataset exists (in the project)."""
        await self._get(dataset_id, project_id)

    async def details(self, dataset_id: str, project_id: str | None = None) -> dict[str, Any]:
        """The dataset's metadata with its file list and the first records of a text file (as for run artifacts)."""
        meta = await self._get(dataset_id, project_id)
        return {**meta, **await run_in_threadpool(describe, meta["path"])}

    async def delete(self, dataset_id: str, project_id: str | None = None) -> None:
        """Delete a dataset; with ``project_id``, one of another project is reported as unknown (ISS-0045)."""
        await self._get(dataset_id, project_id)
        await run_in_threadpool(self.store.delete, dataset_id)

    # ------------------------------------------------------------ explorer (d21 "Datasets", "DatasetExplorer")

    async def _version(self, dataset_id: str, project_id: str, version: str | None) -> dict[str, Any]:
        """The upload of ``version`` of the dataset (default the upload ``dataset_id`` names), in the project."""
        versions = await run_in_threadpool(explorer.family, self.store, dataset_id, project_id)
        return explorer.pick_version(versions, dataset_id, version)

    async def summary(self, dataset_id: str, project_id: str) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            versions = explorer.family(self.store, dataset_id, project_id)
            return explorer.summary(versions, explorer.pick_version(versions, dataset_id, None))

        return await run_in_threadpool(work)

    async def statistics(self, dataset_id: str, project_id: str, version: str | None) -> dict[str, Any]:
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(explorer.dataset_statistics, meta)

    async def profile(self, dataset_id: str, project_id: str, version: str | None) -> dict[str, Any]:
        """The profile of a table, time series or text version; ProfileError when its data cannot be read."""
        meta = await self._version(dataset_id, project_id, version)
        result = await run_in_threadpool(profiler.profile, meta)
        if result is None:
            raise DatasetError(f"A {meta['kind']} dataset has no profile; images have statistics and quality checks")
        return {**result, "target_setting": meta.get("target")}

    async def eda(self, dataset_id: str, project_id: str, version: str | None) -> dict[str, Any]:
        """Suggested charts for exploring one version, by what the data is (tables, time series, text, images)."""
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(eda_charts.eda, meta)

    async def columns(self, dataset_id: str, project_id: str, version: str | None) -> dict[str, Any]:
        """The columns of a table or time series version for a column picker; ProfileError when it cannot be read."""
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(profiler.column_samples, meta)

    async def rows(
        self, dataset_id: str, project_id: str, version: str | None, limit: int, variant: Variant | None = None
    ) -> dict[str, Any]:
        """The first rows of a table or time series version for the explorer's table view (optionally only its
        synthetic or original rows)."""
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(profiler.table_rows, meta, limit, variant)

    async def episodes(
        self, dataset_id: str, project_id: str, version: str | None, start: int, limit: int
    ) -> dict[str, Any]:
        """A page of the episodes of a dataset of episodes; DatasetError for another kind."""
        meta = await self._episode_set(dataset_id, project_id, version)

        def work() -> dict[str, Any]:
            found = episode_sets.overview(meta)
            episodes = found.pop("episodes")
            page = episode_sets.with_returns(meta, episodes[start : start + limit])
            more = start + limit < len(episodes)
            return {**found, "items": page, "next_cursor": str(start + limit) if more else None}

        return await run_in_threadpool(work)

    async def episode(self, dataset_id: str, project_id: str, version: str | None, number: int) -> dict[str, Any]:
        meta = await self._episode_set(dataset_id, project_id, version)
        found = await run_in_threadpool(episode_sets.replay, meta, number)
        base = f"/api/v1/datasets/{meta['id']}/episodes/{number}/frames"
        steps = [
            {**{k: v for k, v in s.items() if k != "has_frame"}, "frame_url": f"{base}/{t}" if s["has_frame"] else None}
            for t, s in enumerate(found["steps"])
        ]
        return {**found, "steps": steps}

    async def episode_frame(self, dataset_id: str, project_id: str, number: int, t: int) -> bytes:
        meta = await self._episode_set(dataset_id, project_id, None)
        return await run_in_threadpool(episode_sets.frame, meta, number, t)

    async def _episode_set(self, dataset_id: str, project_id: str, version: str | None) -> dict[str, Any]:
        meta = await self._version(dataset_id, project_id, version)
        if meta.get("kind") not in episode_sets.KINDS:
            raise DatasetError(f"A {meta['kind']} dataset has no episodes")
        return meta

    async def set_target(
        self, dataset_id: str, project_id: str, version: str | None, column: str | None, task: str
    ) -> dict[str, Any] | None:
        """Set (or with ``column=None`` clear) the column to predict on a table or time series version. DatasetError
        for another kind of dataset, ProfileError for an unknown column or a non-numeric regression target."""
        meta = await self._version(dataset_id, project_id, version)
        if column is None:
            await run_in_threadpool(self.store.set_target, meta["id"], None)
            return None
        if meta.get("kind") not in ("table", "time_series"):
            raise DatasetError("A target column can only be set on a table or time series dataset")

        def check_and_save() -> dict[str, str]:
            kinds = profiler.columns_of(meta)
            if column not in kinds:
                raise profiler.ProfileError(f"The dataset has no column {column!r}")
            if task == "regression" and kinds[column] not in ("numeric", "boolean"):
                raise profiler.ProfileError(f"{column!r} is not numeric, so it cannot be a regression target")
            setting = {"column": column, "task": task}
            self.store.set_target(meta["id"], setting)
            return setting

        return await run_in_threadpool(check_and_save)

    async def quality(self, dataset_id: str, project_id: str, version: str | None) -> Records:
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(explorer.quality_checks, meta)

    async def quality_items(self, dataset_id: str, project_id: str, check_id: str, version: str | None) -> Records:
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(explorer.check_items, meta, check_id)

    async def versions(self, dataset_id: str, project_id: str) -> Records:
        def work() -> Records:
            return explorer.version_list(explorer.family(self.store, dataset_id, project_id))

        return await run_in_threadpool(work)

    async def samples(
        self, dataset_id: str, project_id: str, version: str | None, label: str | None, variant: Variant | None = None
    ) -> Records:
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(explorer.samples, meta, label, variant)

    async def sample_file(self, dataset_id: str, project_id: str, sample_id: str, version: str | None) -> Path:
        meta = await self._version(dataset_id, project_id, version)
        return await run_in_threadpool(explorer.sample_file, meta, sample_id)

    async def thumbnail(self, file: Path, longest_side: int) -> tuple[bytes, str]:
        return await run_in_threadpool(explorer.thumbnail, file, longest_side)

    async def version_diff(self, dataset_id: str, project_id: str, version: str, against: str | None) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            versions = explorer.family(self.store, dataset_id, project_id)
            newer = explorer.pick_version(versions, dataset_id, version)
            if against:
                older = explorer.pick_version(versions, dataset_id, against)
            else:
                position = versions.index(newer)
                if position + 1 >= len(versions):
                    raise DatasetError(f"Version {version} is the first version; pass against=<version>")
                older = versions[position + 1]
            return explorer.version_diff(newer, older)

        return await run_in_threadpool(work)
