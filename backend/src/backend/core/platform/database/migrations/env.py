"""Alembic environment for the run store (ISS-0004). Run from RunStore.start(), or by hand:

cd backend && .venv/bin/alembic upgrade head      # uses RUN_STORE_URL or var/runs.db
"""

from __future__ import annotations

import asyncio

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from backend.core.platform.database.base import (  # tables register on Base as their stores are imported; upgrade does not need them
    Base,
    begin_schema_change,
    default_url,
)

config = context.config
target_metadata = Base.metadata


def _run(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


async def _run_async(url: str) -> None:
    engine = create_async_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(begin_schema_change)
        await conn.run_sync(_run)
    await engine.dispose()


url = config.get_main_option("sqlalchemy.url") or default_url()
connection = config.attributes.get("connection")
if connection is not None:
    _run(connection)
elif context.is_offline_mode():
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    asyncio.run(_run_async(url))
