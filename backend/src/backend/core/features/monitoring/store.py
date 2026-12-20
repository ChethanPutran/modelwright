"""Monitoring tables (D22 §3.4, Alembic revision 0016): per-minute metric buckets, drift scores, alert rules, alerts.

Buckets and drift scores are keyed by deployment id only: a deployment id (the deployment step's job id) belongs to
one project, and every read goes through a deployment the caller's project owns. Rules and alerts also carry
``project_id`` because they are listed and edited directly.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, case, delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.features.monitoring import histogram
from backend.core.platform.database.base import Base, create_engine

RULE_PREFIX = "rl_"
ALERT_PREFIX = "al_"
OPEN, RESOLVED = "open", "resolved"


class MetricBucketRow(Base):
    __tablename__ = "deployment_metric_buckets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    deployment_id: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bucket_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    requests: Mapped[int] = mapped_column(Integer)
    errors: Mapped[int] = mapped_column(Integer)
    latency_hist: Mapped[list[int]] = mapped_column(JSON)
    latency_p50_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_p95_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    class_counts: Mapped[dict[str, int]] = mapped_column(JSON)


class DriftScoreRow(Base):
    __tablename__ = "drift_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    deployment_id: Mapped[str] = mapped_column(String(64))
    input: Mapped[str] = mapped_column(String(128))
    measure: Mapped[str] = mapped_column(String(8))
    score: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class AlertRuleRow(Base):
    __tablename__ = "alert_rules"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    metric: Mapped[str] = mapped_column(String(32))
    feature: Mapped[str | None] = mapped_column(String(128), nullable=True)
    threshold: Mapped[float] = mapped_column(Float)
    for_minutes: Mapped[int] = mapped_column(Integer)
    severity: Mapped[str] = mapped_column(String(16))
    enabled: Mapped[bool] = mapped_column(Boolean)


class DeploymentAlertRow(Base):
    __tablename__ = "deployment_alerts"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    deployment_id: Mapped[str] = mapped_column(String(64))
    rule_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    severity: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))
    message: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def utc(value: datetime | None) -> datetime | None:
    """Times are stored in UTC; SQLite returns them without a zone."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:12]


def _bucket_view(row: MetricBucketRow) -> dict[str, Any]:
    return {
        "model_version": row.model_version,
        "bucket_start": utc(row.bucket_start),
        "requests": row.requests,
        "errors": row.errors,
        "latency_hist": list(row.latency_hist or []),
        "class_counts": dict(row.class_counts or {}),
    }


def _rule_view(row: AlertRuleRow) -> dict[str, Any]:
    return {
        "rule_id": row.id,
        "metric": row.metric,
        "feature": row.feature,
        "threshold": row.threshold,
        "for_minutes": row.for_minutes,
        "severity": row.severity,
        "enabled": row.enabled,
    }


def _alert_view(row: DeploymentAlertRow) -> dict[str, Any]:
    return {
        "alert_id": row.id,
        "severity": row.severity,
        "status": row.status,
        "message": row.message,
        "rule_id": row.rule_id,
        "started_at": utc(row.started_at),
        "resolved_at": utc(row.resolved_at),
    }


class MonitoringStore:
    """Async store of the monitoring tables (one engine on the run-store database)."""

    def __init__(self, url: str) -> None:
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        """Apply pending migrations once."""
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                from backend.core.platform.database.base import migrate_engine

                await migrate_engine(self._engine)
                self._ready = True

    async def close(self) -> None:
        """Dispose of the engine."""
        await self._engine.dispose()

    async def _run(self, work: Any) -> Any:
        await self.ready()
        async with self._session() as session, session.begin():
            return await work(session)

    # --- buckets ----------------------------------------------------------------------------------------------------

    async def add_to_bucket(
        self,
        deployment_id: str,
        model_version: int | None,
        bucket_start: datetime,
        requests: int,
        errors: int,
        latency_hist: list[int],
        class_counts: dict[str, int],
    ) -> None:
        """Add counts to the minute bucket of (deployment, version), creating it; percentiles are recomputed."""

        async def work(session: AsyncSession) -> None:
            version_match = (
                MetricBucketRow.model_version.is_(None)
                if model_version is None
                else MetricBucketRow.model_version == model_version
            )
            row = (
                await session.execute(
                    select(MetricBucketRow).where(
                        MetricBucketRow.deployment_id == deployment_id,
                        version_match,
                        MetricBucketRow.bucket_start == bucket_start,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                row = MetricBucketRow(
                    deployment_id=deployment_id,
                    model_version=model_version,
                    bucket_start=bucket_start,
                    requests=0,
                    errors=0,
                    latency_hist=histogram.empty(),
                    class_counts={},
                )
                session.add(row)
            row.requests += requests
            row.errors += errors
            hist = histogram.merge([list(row.latency_hist or []), latency_hist])
            row.latency_hist = hist
            classes = dict(row.class_counts or {})
            for label, count in class_counts.items():
                classes[label] = classes.get(label, 0) + int(count)
            row.class_counts = classes
            row.latency_p50_ms = histogram.percentile(hist, 0.5)
            row.latency_p95_ms = histogram.percentile(hist, 0.95)

        await self._run(work)

    async def buckets(
        self, deployment_id: str, since: datetime, until: datetime | None = None, model_version: int | None = None
    ) -> list[dict[str, Any]]:
        """Buckets of a deployment from ``since`` (inclusive) to ``until`` (exclusive), oldest first; all versions
        unless ``model_version`` is given."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            query = select(MetricBucketRow).where(
                MetricBucketRow.deployment_id == deployment_id, MetricBucketRow.bucket_start >= since
            )
            if until is not None:
                query = query.where(MetricBucketRow.bucket_start < until)
            if model_version is not None:
                query = query.where(MetricBucketRow.model_version == model_version)
            rows = (await session.execute(query.order_by(MetricBucketRow.bucket_start))).scalars()
            return [_bucket_view(r) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def delete_buckets_before(self, cutoff: datetime) -> None:
        """Retention: drop buckets and drift scores older than ``cutoff``."""

        async def work(session: AsyncSession) -> None:
            await session.execute(delete(MetricBucketRow).where(MetricBucketRow.bucket_start < cutoff))
            await session.execute(delete(DriftScoreRow).where(DriftScoreRow.at < cutoff))

        await self._run(work)

    # --- drift ------------------------------------------------------------------------------------------------------

    async def add_drift(
        self, deployment_id: str, input_name: str, measure: str, score: float, status: str, at: datetime
    ) -> None:
        """Record one drift measurement."""

        async def work(session: AsyncSession) -> None:
            session.add(
                DriftScoreRow(
                    deployment_id=deployment_id, input=input_name, measure=measure, score=score, status=status, at=at
                )
            )

        await self._run(work)

    async def drift(self, deployment_id: str, since: datetime) -> list[dict[str, Any]]:
        """Drift measurements of a deployment since ``since``, oldest first."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(DriftScoreRow)
                    .where(DriftScoreRow.deployment_id == deployment_id, DriftScoreRow.at >= since)
                    .order_by(DriftScoreRow.at)
                )
            ).scalars()
            return [
                {"input": r.input, "measure": r.measure, "score": r.score, "status": r.status, "at": utc(r.at)}
                for r in rows
            ]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    # --- rules ------------------------------------------------------------------------------------------------------

    async def rules(self, project_id: str, deployment_id: str) -> list[dict[str, Any]]:
        """Stored rules of a deployment (empty = never saved)."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(AlertRuleRow)
                    .where(AlertRuleRow.project_id == project_id, AlertRuleRow.deployment_id == deployment_id)
                    .order_by(AlertRuleRow.metric, AlertRuleRow.id)
                )
            ).scalars()
            return [_rule_view(r) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def replace_rules(
        self, project_id: str, deployment_id: str, rules: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Replace every rule of a deployment in one transaction; a rule keeps its id when it had one of this
        deployment, otherwise it gets a new one."""

        async def work(session: AsyncSession) -> None:
            where = (AlertRuleRow.project_id == project_id, AlertRuleRow.deployment_id == deployment_id)
            existing = set((await session.execute(select(AlertRuleRow.id).where(*where))).scalars())
            await session.execute(delete(AlertRuleRow).where(*where))
            for rule in rules:
                rule_id = rule.get("rule_id")
                session.add(
                    AlertRuleRow(
                        id=rule_id if rule_id in existing else _new_id(RULE_PREFIX),
                        project_id=project_id,
                        deployment_id=deployment_id,
                        metric=rule["metric"],
                        feature=rule.get("feature"),
                        threshold=float(rule["threshold"]),
                        for_minutes=int(rule["for_minutes"]),
                        severity=rule["severity"],
                        enabled=bool(rule["enabled"]),
                    )
                )

        await self._run(work)
        return await self.rules(project_id, deployment_id)

    # --- alerts -----------------------------------------------------------------------------------------------------

    async def open_alerts(self, deployment_id: str) -> list[dict[str, Any]]:
        """Open alerts of a deployment."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(DeploymentAlertRow).where(
                        DeploymentAlertRow.deployment_id == deployment_id, DeploymentAlertRow.status == OPEN
                    )
                )
            ).scalars()
            return [_alert_view(r) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def add_alert(
        self,
        project_id: str,
        deployment_id: str,
        rule_id: str | None,
        severity: str,
        message: str,
        started_at: datetime,
        resolved_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Open an alert (or record a one-off event, already resolved, when ``resolved_at`` is given)."""

        async def work(session: AsyncSession) -> dict[str, Any]:
            row = DeploymentAlertRow(
                id=_new_id(ALERT_PREFIX),
                project_id=project_id,
                deployment_id=deployment_id,
                rule_id=rule_id,
                severity=severity,
                status=RESOLVED if resolved_at else OPEN,
                message=message,
                started_at=started_at,
                resolved_at=resolved_at,
            )
            session.add(row)
            return _alert_view(row)

        result: dict[str, Any] = await self._run(work)
        return result

    async def resolve_alert(self, alert_id: str, resolved_at: datetime, message: str | None = None) -> None:
        """Mark an open alert resolved (optionally rewriting its message)."""

        async def work(session: AsyncSession) -> None:
            row = await session.get(DeploymentAlertRow, alert_id)
            if row is not None and row.status == OPEN:
                row.status = RESOLVED
                row.resolved_at = resolved_at
                if message:
                    row.message = message

        await self._run(work)

    async def alerts(
        self, project_id: str, deployment_id: str, status: str | None, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], bool]:
        """A page of a deployment's alerts, open first then newest; returns (items, more)."""

        async def work(session: AsyncSession) -> tuple[list[dict[str, Any]], bool]:
            query = select(DeploymentAlertRow).where(
                DeploymentAlertRow.project_id == project_id, DeploymentAlertRow.deployment_id == deployment_id
            )
            if status:
                query = query.where(DeploymentAlertRow.status == status)
            open_first = case((DeploymentAlertRow.status == OPEN, 0), else_=1)
            query = query.order_by(open_first, DeploymentAlertRow.started_at.desc(), DeploymentAlertRow.id)
            rows = list((await session.execute(query.offset(offset).limit(limit + 1))).scalars())
            return [_alert_view(r) for r in rows[:limit]], len(rows) > limit

        result: tuple[list[dict[str, Any]], bool] = await self._run(work)
        return result

    async def project_alerts(self, project_id: str, limit: int) -> list[dict[str, Any]]:
        """The project's newest alerts across deployments (for notifications), each with its ``deployment_id``."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            query = (
                select(DeploymentAlertRow)
                .where(DeploymentAlertRow.project_id == project_id)
                .order_by(DeploymentAlertRow.started_at.desc())
                .limit(limit)
            )
            return [{**_alert_view(r), "deployment_id": r.deployment_id} for r in (await session.execute(query)).scalars()]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def count_open(self, deployment_id: str) -> int:
        """Number of open alerts of a deployment."""

        async def work(session: AsyncSession) -> int:
            return int(
                (
                    await session.execute(
                        select(func.count())
                        .select_from(DeploymentAlertRow)
                        .where(DeploymentAlertRow.deployment_id == deployment_id, DeploymentAlertRow.status == OPEN)
                    )
                ).scalar_one()
            )

        result: int = await self._run(work)
        return result


_store: MonitoringStore | None = None


def get_monitoring_store() -> MonitoringStore:
    """The process-wide store on the run-store database."""
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = MonitoringStore(default_url())
    return _store


async def reset_monitoring_store() -> None:
    """Tests and shutdown: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
