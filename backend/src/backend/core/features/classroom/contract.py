"""What the API routes need of the classroom plugin."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from backend.core.features.classroom.store import ClassroomStore

CLASSROOM = "classroom"  # the feature's id; its service is made from the store and a reader of one run
RunSnapshot = Callable[[str], Awaitable[dict[str, Any] | None]]


class ClassroomError(ValueError):
    """A request the classroom cannot honour (bad run, sort, bundle)."""


class ClassroomNotFoundError(LookupError):
    """No such course, assignment or bundle in the project."""


class ClassroomConflictError(ClassroomError):
    """The request clashes with what is stored."""


class ClassroomService(Protocol):
    """The operations of the Classroom screen."""

    store: ClassroomStore

    async def course(self, project_id: str, is_instructor: bool) -> dict[str, Any]: ...

    async def set_course(self, project_id: str, code: str, title: str) -> None: ...

    async def enrol(self, project_id: str, user_id: str, name: str) -> None: ...

    async def create_assignment(self, project_id: str, request: dict[str, Any]) -> dict[str, Any]: ...

    async def assignment(self, project_id: str, assignment_id: str) -> dict[str, Any]: ...

    async def students(
        self, project_id: str, assignment_id: str, sort: str, offset: int, limit: int
    ) -> dict[str, Any]: ...

    async def results(self, project_id: str, assignment_id: str, limit: int) -> list[dict[str, Any]]: ...

    async def record_submission(
        self, project_id: str, assignment_id: str, user_id: str, name: str, request: dict[str, Any]
    ) -> dict[str, Any]: ...

    async def bundles(self, project_id: str) -> list[dict[str, Any]]: ...

    async def publish_bundle(self, project_id: str, title: str, export: dict[str, Any]) -> dict[str, Any]: ...
