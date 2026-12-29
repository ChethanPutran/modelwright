"""Persistence of storage connections and Hub imports (tables of revision 0014, in the run-store database)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from backend.core.features.data_sources.models import DatasetImportRow, DataSourceError, StorageConnectionRow
from backend.core.platform.database.base import changed_rows, create_engine

CONNECTION_PREFIX, IMPORT_PREFIX = "sc_", "di_"
RUNNING, FAILED = "running", "failed"
ACCESS = ("read_only", "read_write")


def aware(value: datetime) -> datetime:
    """A stored time as UTC (SQLite drops the zone)."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class DataSourceStore:
    """Async store of ``storage_connections`` and ``dataset_imports``; the schema is migrated on first use."""

    def __init__(self, url: str, migrate: bool = True) -> None:
        """``migrate=False``: the schema is known to be current (a data job's own store, ISS-0200), so it is not
        checked again (Alembic is not safe to run twice at once in one process)."""
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = not migrate
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                from backend.core.platform.database.base import migrate_engine

                await migrate_engine(self._engine)
                self._ready = True

    async def close(self) -> None:
        await self._engine.dispose()

    # ---------------------------------------------------------------- connections

    async def connections(self, project_id: str) -> list[StorageConnectionRow]:
        await self.ready()
        query = (
            select(StorageConnectionRow)
            .where(StorageConnectionRow.project_id == project_id)
            .order_by(StorageConnectionRow.created_at)
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def add_connection(
        self, project_id: str, provider_id: str, uri: str, access: str, secret_name: str | None, created_by: str
    ) -> StorageConnectionRow:
        """Record a connection (its credentials stay in ``secrets``, named by ``secret_name``)."""
        if access not in ACCESS:
            raise DataSourceError(f"Access is one of {', '.join(ACCESS)}")
        await self.ready()
        row = StorageConnectionRow(
            id=f"{CONNECTION_PREFIX}{uuid.uuid4().hex[:16]}",
            project_id=project_id,
            provider_id=provider_id,
            uri=uri,
            access=access,
            secret_name=secret_name,
            created_by_id=created_by,
            created_at=datetime.now(UTC),
        )
        async with self._session() as session, session.begin():
            session.add(row)
        return row

    async def connection(self, project_id: str, connection_id: str) -> StorageConnectionRow | None:
        await self.ready()
        async with self._session() as session:
            row = await session.get(StorageConnectionRow, connection_id)
        return row if row is not None and row.project_id == project_id else None

    async def update_connection(
        self, project_id: str, connection_id: str, values: dict[str, str | None]
    ) -> StorageConnectionRow | None:
        """Change ``provider_id``, ``uri``, ``access`` or ``secret_name`` of a connection; None when there is none."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(StorageConnectionRow, connection_id)
            if row is None or row.project_id != project_id:
                return None
            for key, value in values.items():
                setattr(row, key, value)
        return row

    async def delete_connection(self, project_id: str, connection_id: str) -> bool:
        await self.ready()
        async with self._session() as session, session.begin():
            result = await session.execute(
                delete(StorageConnectionRow).where(
                    StorageConnectionRow.id == connection_id, StorageConnectionRow.project_id == project_id
                )
            )
        return bool(changed_rows(result))

    # ---------------------------------------------------------------- imports

    async def start_import(
        self, project_id: str, provider_id: str, ref: str, config: str | None, splits: list[str], job_id: str
    ) -> DatasetImportRow:
        await self.ready()
        row = DatasetImportRow(
            id=f"{IMPORT_PREFIX}{uuid.uuid4().hex[:16]}",
            project_id=project_id,
            provider_id=provider_id,
            ref=ref,
            config=config,
            splits=splits,
            dataset_id=None,
            dataset_version=None,
            job_id=job_id,
            status=RUNNING,
            imported_at=datetime.now(UTC),
        )
        async with self._session() as session, session.begin():
            session.add(row)
        return row

    async def finish_import(
        self, import_id: str, status: str, dataset_id: str | None, dataset_version: str | None
    ) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(DatasetImportRow, import_id)
            if row is None:
                return
            row.status = status
            row.dataset_id = dataset_id
            row.dataset_version = dataset_version
            if status == "completed":
                row.imported_at = datetime.now(UTC)

    async def fail_unfinished(self) -> int:
        """Server start: imports left ``running`` by a previous process (their job died with it) become ``failed``;
        returns how many (ISS-0151)."""
        await self.ready()
        async with self._session() as session, session.begin():
            result = await session.execute(
                update(DatasetImportRow).where(DatasetImportRow.status == RUNNING).values(status=FAILED)
            )
        return int(changed_rows(result) or 0)

    async def imported(self, project_id: str, provider_id: str, refs: Sequence[str]) -> dict[str, DatasetImportRow]:
        """ref -> the project's latest completed import of it."""
        if not refs:
            return {}
        await self.ready()
        query = (
            select(DatasetImportRow)
            .where(
                DatasetImportRow.project_id == project_id,
                DatasetImportRow.provider_id == provider_id,
                DatasetImportRow.ref.in_(list(refs)),
                DatasetImportRow.status == "completed",
            )
            .order_by(DatasetImportRow.imported_at)
        )
        async with self._session() as session:
            return {row.ref: row for row in (await session.execute(query)).scalars()}

    async def imports(self, project_id: str) -> list[DatasetImportRow]:
        """The project's imports, newest first."""
        await self.ready()
        query = (
            select(DatasetImportRow)
            .where(DatasetImportRow.project_id == project_id)
            .order_by(DatasetImportRow.imported_at.desc())
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())


_store: DataSourceStore | None = None


def get_data_source_store() -> DataSourceStore:
    """The process's store on the run-store database (re-made when ``RUN_STORE_URL`` changes, as in tests)."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:
        _store = DataSourceStore(url)
    return _store


async def reset_data_source_store() -> None:
    """Tests and shutdown: drop the cached store."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
