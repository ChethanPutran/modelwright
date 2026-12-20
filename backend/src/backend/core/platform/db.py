"""Shared plumbing of the stores that keep their rows in the run-store database (``RUN_STORE_URL``).

``MigratedStore`` owns an async engine and session factory and brings the schema to the latest Alembic revision on
first use; ``utc`` restores the zone SQLite drops from stored times.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from backend.core.platform.database.base import create_engine


def utc(value: datetime | None) -> datetime | None:
    """Times are stored in UTC; SQLite returns them without a zone."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class MigratedStore:
    """An async store on the run-store database; ``ready()`` migrates the schema once."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session: async_sessionmaker[AsyncSession] = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        """Migrate the schema to the latest revision (once per store)."""
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                from backend.core.platform.database.base import migrate_engine

                await migrate_engine(self._engine)
                self._ready = True

    async def close(self) -> None:
        """Dispose of the engine (shutdown, tests)."""
        await self._engine.dispose()
