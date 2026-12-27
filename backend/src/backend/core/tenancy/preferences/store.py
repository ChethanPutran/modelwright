"""The ``user_preferences`` table (Alembic revision 0017): one row per subject, written on first change."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.sql_store import SqlStore, aware, default_url

logger = logging.getLogger(__name__)

NOTIFICATIONS_KEY = "notifications"
TOUR_KEY = "tour"


class _Base(DeclarativeBase):
    pass


class UserPreferenceRow(_Base):
    __tablename__ = "user_preferences"

    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    onboarding_dismissed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    preferences: Mapped[dict[str, Any]] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PreferenceStore(SqlStore):
    """Reads and writes one user's preferences."""

    async def onboarding_dismissed_at(self, subject: str) -> datetime | None:
        """When the user skipped the first-run page, or None."""
        await self.ready()
        async with self._session() as session:
            row = await session.get(UserPreferenceRow, subject)
        if row is None or row.onboarding_dismissed_at is None:
            return None
        return aware(row.onboarding_dismissed_at)

    async def dismiss_onboarding(self, subject: str) -> datetime:
        """Record that the user skipped the first-run page (the first time counts); returns when."""
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = await session.get(UserPreferenceRow, subject)
            if row is None:
                row = UserPreferenceRow(subject=subject, preferences={}, updated_at=now)
                session.add(row)
            if row.onboarding_dismissed_at is None:
                row.onboarding_dismissed_at = now
                row.updated_at = now
            dismissed = aware(row.onboarding_dismissed_at)
        logger.info("Onboarding dismissed by %s", subject)
        return dismissed

    async def tour_completed_at(self, subject: str) -> datetime | None:
        """When the user finished or skipped the product tour, or None."""
        await self.ready()
        async with self._session() as session:
            row = await session.get(UserPreferenceRow, subject)
        completed = ((row.preferences if row else None) or {}).get(TOUR_KEY, {}).get("completed_at")
        return datetime.fromisoformat(completed) if completed else None

    async def complete_tour(self, subject: str) -> datetime:
        """Record that the user finished or skipped the product tour (the first time counts); returns when."""
        completed = await self.tour_completed_at(subject)
        if completed is not None:
            return completed
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = await session.get(UserPreferenceRow, subject)
            if row is None:
                row = UserPreferenceRow(subject=subject, preferences={}, updated_at=now)
                session.add(row)
            row.preferences = {**(row.preferences or {}), TOUR_KEY: {"completed_at": now.isoformat()}}
            row.updated_at = now
        logger.info("Product tour completed by %s", subject)
        return now

    async def disabled_notification_kinds(self, subject: str) -> list[str]:
        """The notification kinds the user turned off (none by default)."""
        await self.ready()
        async with self._session() as session:
            row = await session.get(UserPreferenceRow, subject)
        return list(((row.preferences if row else None) or {}).get(NOTIFICATIONS_KEY, {}).get("disabled", []))

    async def set_disabled_notification_kinds(self, subject: str, kinds: list[str]) -> list[str]:
        """Replace the user's turned-off kinds; returns them sorted and without duplicates."""
        await self.ready()
        now = datetime.now(UTC)
        kept = sorted(set(kinds))
        async with self._session() as session, session.begin():
            row = await session.get(UserPreferenceRow, subject)
            if row is None:
                row = UserPreferenceRow(subject=subject, preferences={}, updated_at=now)
                session.add(row)
            row.preferences = {**(row.preferences or {}), NOTIFICATIONS_KEY: {"disabled": kept}}
            row.updated_at = now
        return kept


_store: PreferenceStore | None = None


def get_preference_store() -> PreferenceStore:
    """The store for the configured run-store database."""
    global _store
    url = default_url()
    if _store is None or _store.url != url:
        _store = PreferenceStore(url)
    return _store


async def reset_preference_store() -> None:
    """Tests and shutdown: drop the cached store."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
