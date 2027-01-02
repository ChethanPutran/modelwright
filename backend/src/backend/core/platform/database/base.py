"""Schema foundation of the platform database: one declarative `Base`, the Alembic history and the URL.

Every store (runs, identity, audit, registry, rollouts, ...) keeps its rows in this database, so the foundation lives
in the platform layer; each store owns its tables and queries. The schema is the Alembic history in `migrations/`,
applied by `migrate` the first time a store opens the database.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import weakref
from pathlib import Path
from typing import IO, Any, cast

from sqlalchemy import Connection, CursorResult, Result, event, inspect
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.orm import DeclarativeBase

logger = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).with_name("migrations")
LEGACY_REVISION = "0001"  # what the pre-migration create_all() produced


class Base(DeclarativeBase):
    pass


SQLITE_BUSY_TIMEOUT_SECONDS = 30


def _sqlite_pragmas(dbapi_connection: Any, _record: Any) -> None:
    """WAL lets readers run while a writer writes; the busy timeout makes a writer wait for the lock instead of failing
    at once with ``database is locked`` (ISS-0221)."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_SECONDS * 1000}")
    finally:
        cursor.close()


def create_engine(url: str) -> AsyncEngine:
    """The async engine every store uses; SQLite engines get WAL and a busy timeout."""
    if not url.startswith("sqlite"):
        return create_async_engine(url, future=True)
    engine = create_async_engine(url, future=True, connect_args={"timeout": SQLITE_BUSY_TIMEOUT_SECONDS})
    event.listen(engine.sync_engine, "connect", _sqlite_pragmas)
    return engine


def changed_rows(result: Result[Any]) -> int:
    """How many rows an UPDATE or DELETE run through a session changed. A session's result is typed as a general
    ``Result``, but such a statement always answers with a ``CursorResult``."""
    return cast(CursorResult[Any], result).rowcount


def begin_schema_change(connection: Connection) -> None:
    """Make the schema changes that follow on ``connection`` one transaction, also on SQLite.

    Python's SQLite driver opens no transaction for ``CREATE TABLE``, so every statement would be kept at once: a server
    stopped during its first migration left tables without a revision, and each later start failed with "table ...
    already exists" (ISS-0627).
    """
    if connection.dialect.name != "sqlite":
        return
    driver: Any = connection.connection.driver_connection
    if not driver.in_transaction:
        connection.exec_driver_sql("BEGIN IMMEDIATE")


def migrate(connection: Connection) -> None:
    """Bring the schema to the latest revision, or leave it as it was (sync; run through ``AsyncConnection.run_sync``)."""
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    config.attributes["connection"] = connection
    begin_schema_change(connection)
    tables = set(inspect(connection).get_table_names())
    if "pipeline_runs" in tables and "alembic_version" not in tables:
        logger.info("Run store predates migrations; stamping it at revision %s", LEGACY_REVISION)
        command.stamp(config, LEGACY_REVISION)
    command.upgrade(config, "head")


# One lock per event loop: Alembic keeps the running migration in module globals, so two stores migrating at once
# (the lifespan's background tasks and the first requests) break each other (ISS-0218).
_MIGRATION_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
# Those globals are the process's, and a step's thread runs a loop of its own, so the loops take turns too (ISS-0734).
_PROCESS_LOCK = threading.Lock()
_LOCK_POLL_SECONDS = 0.05


def _lock_database_file(engine: AsyncEngine) -> IO[str] | None:
    """Take an exclusive lock shared by every process using the same SQLite file; ``None`` when there is nothing to lock.

    The first start of a stack opens one empty database from several processes (API, coordinator, workers) at once;
    without this lock they each run the migrations and the loser fails with "table ... already exists" (ISS-0286). The
    lock is a file next to the database (``<db>.migrate.lock``) that is held until the returned handle is closed. A
    server database (Postgres) and platforms without ``fcntl`` are not locked here. Blocks until the lock is free.
    """
    path = engine.url.database if engine.url.get_backend_name() == "sqlite" else None
    if not path or path == ":memory:":
        return None
    try:
        import fcntl
    except ImportError:  # not POSIX
        logger.warning("No cross-process migration lock on this platform (no fcntl)")
        return None
    handle = Path(f"{path}.migrate.lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


async def migrate_engine(engine: AsyncEngine) -> None:
    """``migrate`` on ``engine``, one store at a time in this process and one process at a time per SQLite file."""
    loop = asyncio.get_running_loop()
    lock = _MIGRATION_LOCKS.setdefault(loop, asyncio.Lock())
    async with lock:
        # Polled rather than waited for in a thread: a cancelled wait must not leave the lock taken.
        while not _PROCESS_LOCK.acquire(blocking=False):
            await asyncio.sleep(_LOCK_POLL_SECONDS)
        try:
            handle = await asyncio.to_thread(_lock_database_file, engine)  # may wait for another process
            try:
                async with engine.begin() as conn:
                    await conn.run_sync(migrate)
            finally:
                if handle is not None:
                    handle.close()
        finally:
            _PROCESS_LOCK.release()


def default_url() -> str:
    from backend.core.platform.config import settings

    if settings.RUN_STORE_URL:
        return settings.RUN_STORE_URL
    return f"sqlite+aiosqlite:///{settings.RUNTIME_PATH / 'runs.db'}"
