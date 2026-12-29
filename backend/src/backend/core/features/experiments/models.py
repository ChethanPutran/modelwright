"""States of experiments and their runs, and the errors the service raises."""

from __future__ import annotations

from enum import StrEnum


class ExperimentStatus(StrEnum):
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


TERMINAL = {ExperimentStatus.COMPLETED, ExperimentStatus.STOPPED, ExperimentStatus.FAILED}


class ExperimentError(ValueError):
    """A request that cannot be run or compared fairly; the message says what to change (400)."""


class ExperimentNotFoundError(LookupError):
    """No experiment with that id in the project (404)."""


class ExperimentStateError(RuntimeError):
    """The action does not apply to the experiment in its current state (409)."""
