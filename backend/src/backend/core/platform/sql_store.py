"""Shared base of the async SQL stores that live in the run-store database (``RUN_STORE_URL``).

Each store owns its ORM rows; the schema is the run store's Alembic history, applied on first use. A store is cached
per URL by its getter, so tests that point ``RUN_STORE_URL`` at a temporary database get a fresh one.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from backend.core.platform.database.base import create_engine


def aware(value: datetime) -> datetime:
    """SQLite returns naive datetimes; every time stored here is UTC."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class SqlStore:
    """An async engine and session factory over the run-store database, migrated on first use."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session: async_sessionmaker[AsyncSession] = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        """Apply the schema migrations once."""
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                from backend.core.platform.database.base import migrate_engine

                await migrate_engine(self._engine)
                self._ready = True

    async def close(self) -> None:
        """Dispose of the engine's connections."""
        await self._engine.dispose()


def default_url() -> str:
    """The run-store database URL from the settings."""
    from backend.core.platform.database.base import default_url as run_store_url

    return run_store_url()
