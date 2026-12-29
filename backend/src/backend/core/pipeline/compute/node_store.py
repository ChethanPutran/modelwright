"""Compute nodes and their worker plans (D23 §4, §5.2; tables ``compute_nodes`` and ``compute_units``, migration 0033).

The API and UI are the only writers. Each change of a node's units bumps its ``plan_version``; ``plan.PlanPublisher``
then mirrors the plan to Redis for the node's agent. A node added without units gets the auto layout.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.pipeline.compute.nodes import ComputeUnit, GpuInfo, Node, auto_layout, validate_plan
from backend.core.platform.database.base import Base, changed_rows, create_engine


class ComputeNodeRow(Base):
    __tablename__ = "compute_nodes"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    kind: Mapped[str] = mapped_column(String(16))
    host: Mapped[str | None] = mapped_column(String(255), nullable=True)
    user: Mapped[str | None] = mapped_column(String(64), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    runtime: Mapped[str] = mapped_column(String(16))
    allow_gpu_sharing: Mapped[bool] = mapped_column(Boolean)
    status: Mapped[str] = mapped_column(String(16))
    gpus: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    plan_version: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ComputeUnitRow(Base):
    __tablename__ = "compute_units"

    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    node_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(32))
    position: Mapped[int] = mapped_column(Integer)
    spec: Mapped[dict[str, Any]] = mapped_column(JSON)


_NODE_FIELDS = ("name", "kind", "host", "user", "provider", "runtime", "allow_gpu_sharing", "status")
_SPEC_EXCLUDE = {"id", "name", "node_id"}


class NodeNotFoundError(LookupError):
    """No node with that id."""


def _node(row: ComputeNodeRow) -> Node:
    return Node.model_validate(
        {"id": row.id, **{field: getattr(row, field) for field in _NODE_FIELDS}, "gpus": row.gpus}
    )


def _unit(row: ComputeUnitRow) -> ComputeUnit:
    return ComputeUnit.model_validate({**row.spec, "id": row.id, "name": row.name, "node_id": row.node_id})


class NodeStore:
    """Async store of nodes and their units; the schema is migrated on first use."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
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

    async def save_node(
        self, node: Node, units: list[ComputeUnit] | None = None
    ) -> tuple[Node, list[ComputeUnit], int]:
        """Add or update ``node``. ``units`` replaces its plan (validated); ``None`` keeps the plan of a known node and
        gives a new one the auto layout. Returns the node, its units and the plan version."""
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = await session.get(ComputeNodeRow, node.id)
            values = node.model_dump(mode="json", include=set(_NODE_FIELDS) | {"gpus"})
            if row is None:
                row = ComputeNodeRow(id=node.id, plan_version=0, created_at=now, updated_at=now, **values)
                session.add(row)
                if units is None:
                    units = auto_layout(node)
            else:
                for field, value in values.items():
                    setattr(row, field, value)
                row.updated_at = now
            if units is None:
                current = await self._units(session, node.id)
                validate_plan(node, current)
                return node, current, row.plan_version
            validate_plan(node, units)
            await self._replace_units(session, node.id, units)
            row.plan_version += 1
            return node, list(units), row.plan_version

    async def set_units(self, node_id: str, units: list[ComputeUnit]) -> tuple[Node, list[ComputeUnit], int]:
        """Replace the plan of a known node (validated); bumps the version."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(ComputeNodeRow, node_id)
            if row is None:
                raise NodeNotFoundError(f"No compute node {node_id!r}")
            node = _node(row)
            validate_plan(node, units)
            await self._replace_units(session, node_id, units)
            row.plan_version += 1
            row.updated_at = datetime.now(UTC)
            return node, list(units), row.plan_version

    async def set_gpus(self, node_id: str, gpus: list[GpuInfo]) -> None:
        """Record the GPUs the node's agent detected (does not change the plan or its version)."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(ComputeNodeRow, node_id)
            if row is None:
                raise NodeNotFoundError(f"No compute node {node_id!r}")
            row.gpus = [gpu.model_dump() for gpu in gpus]

    async def get(self, node_id: str) -> tuple[Node, list[ComputeUnit], int] | None:
        await self.ready()
        async with self._session() as session:
            row = await session.get(ComputeNodeRow, node_id)
            if row is None:
                return None
            return _node(row), await self._units(session, node_id), row.plan_version

    async def nodes(self) -> list[Node]:
        await self.ready()
        async with self._session() as session:
            rows = (await session.execute(select(ComputeNodeRow).order_by(ComputeNodeRow.id))).scalars()
            return [_node(row) for row in rows]

    async def delete(self, node_id: str) -> bool:
        await self.ready()
        async with self._session() as session, session.begin():
            await session.execute(delete(ComputeUnitRow).where(ComputeUnitRow.node_id == node_id))
            result = await session.execute(delete(ComputeNodeRow).where(ComputeNodeRow.id == node_id))
            return bool(changed_rows(result))

    @staticmethod
    async def _units(session: AsyncSession, node_id: str) -> list[ComputeUnit]:
        rows = (
            await session.execute(
                select(ComputeUnitRow).where(ComputeUnitRow.node_id == node_id).order_by(ComputeUnitRow.position)
            )
        ).scalars()
        return [_unit(row) for row in rows]

    @staticmethod
    async def _replace_units(session: AsyncSession, node_id: str, units: list[ComputeUnit]) -> None:
        await session.execute(delete(ComputeUnitRow).where(ComputeUnitRow.node_id == node_id))
        await session.flush()
        for position, unit in enumerate(units):
            session.add(
                ComputeUnitRow(
                    id=unit.id,
                    node_id=node_id,
                    name=unit.name,
                    position=position,
                    spec=unit.model_dump(mode="json", exclude=_SPEC_EXCLUDE),
                )
            )


_store: NodeStore | None = None


def get_node_store() -> NodeStore:
    """The process-wide store on the run-store database (re-created when RUN_STORE_URL changes, as in tests)."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:
        _store = NodeStore(url)
    return _store


async def reset_node_store() -> None:
    global _store
    if _store is not None:
        await _store.close()
    _store = None
