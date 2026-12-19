"""Schema foundation of the platform database: one declarative `Base`, the Alembic history and the URL.

Every store (runs, identity, audit, registry, rollouts, ...) keeps its rows in this database, so the foundation lives
in the platform layer; each store owns its tables and queries. The schema is the Alembic history in `migrations/`,
applied by `migrate` the first time a store opens the database.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from pathlib import Path

from sqlalchemy import Connection, inspect
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import DeclarativeBase

logger = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).with_name("migrations")
LEGACY_REVISION = "0001"  # what the pre-migration create_all() produced


class Base(DeclarativeBase):
    pass


def migrate(connection: Connection) -> None:
    """Bring the schema to the latest revision (sync; run through ``AsyncConnection.run_sync``)."""
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    config.attributes["connection"] = connection
    tables = set(inspect(connection).get_table_names())
    if "pipeline_runs" in tables and "alembic_version" not in tables:
        logger.info("Run store predates migrations; stamping it at revision %s", LEGACY_REVISION)
        command.stamp(config, LEGACY_REVISION)
    command.upgrade(config, "head")


# One lock per event loop: Alembic keeps the running migration in module globals, so two stores migrating at once
# (the lifespan's background tasks and the first requests) break each other (ISS-0218).
_MIGRATION_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()


async def migrate_engine(engine: AsyncEngine) -> None:
    """``migrate`` on ``engine``, one store at a time in this process."""
    loop = asyncio.get_running_loop()
    lock = _MIGRATION_LOCKS.setdefault(loop, asyncio.Lock())
    async with lock, engine.begin() as conn:
        await conn.run_sync(migrate)


def default_url() -> str:
    from backend.core.platform.config import settings

    if settings.RUN_STORE_URL:
        return settings.RUN_STORE_URL
    return f"sqlite+aiosqlite:///{settings.RUNTIME_PATH / 'runs.db'}"
