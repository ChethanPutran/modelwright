"""Data models for distributed shared-memory orchestration."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class TaskPriority(StrEnum):
    """Priority levels used by the task queue."""

    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"
    BACKGROUND = "background"


class TaskState(StrEnum):
    """Lifecycle states for a distributed task."""

    QUEUED = "queued"
    LEASED = "leased"
    RUNNING = "running"
    RETRYING = "retrying"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


# States a task never leaves: its record is final and no worker may write it again.
TERMINAL_STATES = frozenset({TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED})


class OrchestrationTask(BaseModel):
    """A unit of work that can be executed by any worker."""

    task_id: UUID = Field(default_factory=uuid4)
    name: str
    payload: dict[str, Any] = Field(default_factory=dict)
    priority: TaskPriority = Field(default=TaskPriority.NORMAL)
    state: TaskState = Field(default=TaskState.QUEUED)
    attempt: int = Field(default=0)
    max_retries: int = Field(default=3)
    retry_delay_seconds: int = Field(default=5)
    lease_seconds: int = Field(default=30)
    assigned_worker: str | None = Field(default=None)
    # New for every attempt a worker takes on (ISS-0705): the worker may write the record only while it still holds
    # this token, so a worker that lost the task to another one cannot overwrite its record.
    lease_token: str | None = Field(default=None)
    dependencies: list[UUID] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    result: dict[str, Any] | None = Field(default=None)
    error: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)

    def touch(self) -> None:
        self.updated_at = datetime.now(UTC)

    def mark_leased(self, worker_id: str) -> None:
        self.state = TaskState.LEASED
        self.assigned_worker = worker_id
        self.started_at = self.started_at or datetime.now(UTC)
        self.touch()

    def mark_running(self, worker_id: str) -> None:
        self.state = TaskState.RUNNING
        self.assigned_worker = worker_id
        self.started_at = self.started_at or datetime.now(UTC)
        self.touch()

    def mark_succeeded(self, result: dict[str, Any]) -> None:
        self.state = TaskState.SUCCEEDED
        self.result = result
        self.completed_at = datetime.now(UTC)
        self.touch()

    def mark_failed(self, error: str) -> None:
        self.state = TaskState.FAILED
        self.error = error
        self.completed_at = datetime.now(UTC)
        self.touch()

    def mark_cancelled(self) -> None:
        self.state = TaskState.CANCELLED
        self.completed_at = datetime.now(UTC)
        self.touch()

    def should_retry(self) -> bool:
        return self.attempt < self.max_retries

    def schedule_retry(self) -> None:
        self.attempt += 1
        self.state = TaskState.RETRYING
        self.assigned_worker = None
        self.lease_token = None
        self.touch()


class WorkerHeartbeat(BaseModel):
    """Heartbeat payload that workers publish periodically."""

    worker_id: str
    machine_id: str
    status: str = Field(default="healthy")
    active_tasks: int = Field(default=0)
    capacity: int = Field(default=1)
    last_seen: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class SharedMemoryRecord(BaseModel):
    """Generic shared-memory entry stored in Redis."""

    namespace: str
    key: str
    value: Any
    version: int = Field(default=1)
    ttl_seconds: int | None = Field(default=None)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class OrchestrationEvent(BaseModel):
    """Event emitted by the coordinator or a worker."""

    event_type: str
    task_id: UUID | None = Field(default=None)
    worker_id: str | None = Field(default=None)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data: dict[str, Any] = Field(default_factory=dict)