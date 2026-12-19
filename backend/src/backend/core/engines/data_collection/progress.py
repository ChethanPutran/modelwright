"""
Live status of a multi-scraper data collection run.

Every scraper owns a ``ScraperStatus`` and reports what it is doing
(searching, fetching a page, downloading a book, ...). ``CollectionTracker``
aggregates them and pushes throttled snapshots to a callback, which the
data collection handler forwards to the UI over WebSocket.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

SnapshotCallback = Callable[[dict[str, Any]], Awaitable[None] | None]

# Scraper lifecycle
QUEUED = "queued"
SEARCHING = "searching"
FETCHING = "fetching"
WAITING = "waiting"  # reached its share; may resume if others fall short
PAUSED = "paused"  # paused by the user
DONE = "done"
STOPPED = "stopped"  # stopped by the user; keeps what it collected
FAILED = "failed"
CANCELLED = "cancelled"
FINISHED_STATES = {DONE, STOPPED, FAILED, CANCELLED}

# Display names sent with each snapshot, so the monitor holds no copy of them.
STATE_LABELS = {
    QUEUED: "Queued",
    SEARCHING: "Searching",
    FETCHING: "Collecting",
    WAITING: "Share filled",
    PAUSED: "Paused",
    DONE: "Done",
    STOPPED: "Stopped",
    FAILED: "Failed",
    CANCELLED: "Cancelled",
}
RUN_STATE_LABELS = {"running": "Running", "completed": "Completed", "failed": "Failed", "cancelled": "Cancelled"}
KIND_LABELS = {"web": "Web", "encyclopedia": "Encyclopedia", "academic": "Academic", "book": "Book", "dataset": "Dataset"}


def _label(labels: dict[str, str], value: str) -> str:
    return labels.get(value, value.replace("_", " ").capitalize())


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class ScraperStatus:
    """What one scraper is doing and how much it has collected."""

    id: str
    name: str
    kind: str  # web | encyclopedia | academic | book
    quota: int
    state: str = QUEUED
    activity: str = "Waiting to start"
    current_url: str | None = None
    found: int = 0  # candidate URLs / items discovered
    attempted: int = 0  # items fetched or processed
    collected: int = 0  # documents accepted
    rejected: int = 0  # fetched but failed quality checks / duplicates
    errors: int = 0
    characters: int = 0  # total text collected
    last_error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "kind_label": _label(KIND_LABELS, self.kind),
            "quota": self.quota,
            "state": self.state,
            "state_label": _label(STATE_LABELS, self.state),
            "activity": self.activity,
            "current_url": self.current_url,
            "found": self.found,
            "attempted": self.attempted,
            "collected": self.collected,
            "rejected": self.rejected,
            "errors": self.errors,
            "characters": self.characters,
            "last_error": self.last_error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass
class ActivityEvent:
    time: str
    scraper: str
    level: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"time": self.time, "scraper": self.scraper, "level": self.level, "message": self.message}


class CollectionTracker:
    """Aggregates scraper statuses and emits throttled snapshots."""

    def __init__(
        self,
        topic: str,
        limit: int,
        on_snapshot: SnapshotCallback | None = None,
        min_interval_seconds: float = 0.5,
        max_events: int = 50,
    ) -> None:
        self.topic = topic
        self.limit = limit
        self.on_snapshot = on_snapshot
        self.min_interval_seconds = min_interval_seconds
        self.scrapers: dict[str, ScraperStatus] = {}
        self.events: deque[ActivityEvent] = deque(maxlen=max_events)
        self.state = "running"
        self.started_at = _now_iso()
        self.finished_at: str | None = None
        self._start_monotonic = time.monotonic()
        self._last_emit = 0.0
        self._dirty = False
        self._pending_flush: asyncio.Task[None] | None = None
        self.control: str | None = None  # "paused" / "stopped" for the whole step

    # ------------------------------------------------------------------
    # Registration and updates
    # ------------------------------------------------------------------

    def add_scraper(self, scraper_id: str, name: str, kind: str, quota: int) -> ScraperStatus:
        status = ScraperStatus(id=scraper_id, name=name, kind=kind, quota=quota)
        self.scrapers[scraper_id] = status
        return status

    def log(self, scraper_id: str, message: str, level: str = "info") -> None:
        name = self.scrapers[scraper_id].name if scraper_id in self.scrapers else scraper_id
        self.events.append(ActivityEvent(time=_now_iso(), scraper=name, level=level, message=message))

    async def update(
        self, scraper_id: str, *, event: str | None = None, level: str = "info", force: bool = False, **changes: Any
    ) -> None:
        """
        Change a scraper's fields (e.g. ``state=FETCHING, current_url=url``),
        optionally log an activity event, and emit a snapshot if due.
        Counters can be incremented with ``inc_<field>=n``.
        """
        status = self.scrapers[scraper_id]
        for key, value in changes.items():
            if key.startswith("inc_"):
                attr = key[4:]
                setattr(status, attr, getattr(status, attr) + value)
            else:
                setattr(status, key, value)
        if changes.get("state") in (SEARCHING, FETCHING) and status.started_at is None:
            status.started_at = _now_iso()
        if changes.get("state") in FINISHED_STATES:
            status.finished_at = _now_iso()
            status.current_url = None
            force = True
        if event:
            self.log(scraper_id, event, level)
        self._dirty = True
        await self._maybe_emit(force)

    async def touch(self) -> None:
        """Emit a snapshot even if nothing changed (updates elapsed time)."""
        if self.state == "running":
            self._dirty = True
            await self._maybe_emit()

    async def finish(self, state: str = "completed") -> dict[str, Any]:
        self.state = state
        self.finished_at = _now_iso()
        self._dirty = True
        await self._maybe_emit(force=True)
        return self.snapshot()

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    @property
    def total_collected(self) -> int:
        return sum(s.collected for s in self.scrapers.values())

    def progress_percent(self) -> float:
        if self.state != "running":
            return 100.0
        by_count = self.total_collected / self.limit if self.limit else 0.0
        finished = sum(1 for s in self.scrapers.values() if s.state in FINISHED_STATES)
        by_scrapers = finished / len(self.scrapers) if self.scrapers else 0.0
        # Whichever is further along, capped below 100 until finish().
        return round(min(99.0, 100.0 * max(by_count, by_scrapers)), 1)

    def snapshot(self) -> dict[str, Any]:
        scrapers = [s.to_dict() for s in self.scrapers.values()]
        return {
            "type": "data_collection",
            "topic": self.topic,
            "limit": self.limit,
            "state": self.state,
            "state_label": _label(RUN_STATE_LABELS, self.state),
            "progress": self.progress_percent(),
            "total_collected": self.total_collected,
            "total_characters": sum(s.characters for s in self.scrapers.values()),
            "active_scrapers": sum(1 for s in self.scrapers.values() if s.state in (SEARCHING, FETCHING, WAITING)),
            "paused_scrapers": sum(1 for s in self.scrapers.values() if s.state == PAUSED),
            "control": self.control,
            "elapsed_seconds": round(time.monotonic() - self._start_monotonic, 1),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "scrapers": scrapers,
            "events": [e.to_dict() for e in reversed(self.events)],  # newest first
        }

    async def _maybe_emit(self, force: bool = False) -> None:
        if self.on_snapshot is None or not self._dirty:
            return
        now = time.monotonic()
        wait = self.min_interval_seconds - (now - self._last_emit)
        if force or wait <= 0:
            if self._pending_flush is not None:
                self._pending_flush.cancel()
                self._pending_flush = None
            await self._emit()
        elif self._pending_flush is None:
            # Make sure the latest change is sent even if no update follows.
            self._pending_flush = asyncio.create_task(self._flush_later(wait))

    async def _flush_later(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            self._pending_flush = None
            if self._dirty:
                await self._emit()
        except asyncio.CancelledError:
            pass

    async def _emit(self) -> None:
        self._last_emit = time.monotonic()
        self._dirty = False
        callback = self.on_snapshot
        if callback is None:
            return
        try:
            result = callback(self.snapshot())
            if inspect.isawaitable(result):
                await result
        except Exception:  # never let UI reporting break collection
            import logging

            logging.getLogger(__name__).exception("Failed to publish collection snapshot")

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "source": s.id,
                "kind": s.kind,
                "state": s.state,
                "collected": s.collected,
                "rejected": s.rejected,
                "errors": s.errors,
                "last_error": s.last_error,
            }
            for s in self.scrapers.values()
        ]
