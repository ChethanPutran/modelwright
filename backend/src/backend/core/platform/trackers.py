"""Experiment trackers that plugins add (D27 §5, kind ``tracker``): each finished run is handed to all of them.

The run history (``RUN_STORE_URL``) stays the record of a run. A tracker copies it to a tool a team already uses, such as
MLflow, so a tracker that is slow or down never holds up or fails a run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Tracker:
    """``log_run(run)`` copies one finished run. ``run`` is the entry the run history keeps (``status``, ``project_id``,
    ``steps`` with their settings, metrics and metric series, ...), with the project's secrets masked. It is called once
    per run, in a thread; what it raises is logged."""

    id: str
    label: str
    log_run: Callable[[dict[str, Any]], None]


TRACKERS: dict[str, Tracker] = {}


def add_tracker(tracker: Tracker) -> Callable[[], None]:
    """Register a plugin's tracker; returns the undo."""
    if tracker.id in TRACKERS:
        raise ValueError(f"tracker {tracker.id!r} is already registered")
    TRACKERS[tracker.id] = tracker

    def undo() -> None:
        TRACKERS.pop(tracker.id, None)

    return undo


def masked(value: Any, redact: Callable[[str], str]) -> Any:
    """``value`` with ``redact`` applied to every text in it."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {key: masked(item, redact) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [masked(item, redact) for item in value]
    return value
