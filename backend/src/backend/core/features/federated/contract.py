"""What the API routes need of the federated learning plugin."""

from __future__ import annotations

from typing import Any, Protocol

from backend.core.features.federated.store import FederatedStore

FEDERATED = "federated"  # the feature's id; its service is made from the store


class FederatedError(ValueError):
    """A request the federated service cannot honour."""


class FederatedConflictError(FederatedError):
    """The job is in a state that does not allow the request."""


class FederatedService(Protocol):
    """The operations on federated jobs; one service per process, which owns the tasks that run them."""

    store: FederatedStore

    def options(self) -> dict[str, Any]: ...

    def view(self, job: dict[str, Any]) -> dict[str, Any]: ...

    async def get(self, project_id: str, job_id: str) -> dict[str, Any]: ...

    async def list_jobs(self, project_id: str) -> list[dict[str, Any]]: ...

    async def rounds(self, project_id: str, job_id: str) -> list[dict[str, Any]]: ...

    async def contributions(self, project_id: str, job_id: str, round_number: int) -> list[dict[str, Any]]: ...

    async def create(self, project_id: str, request: dict[str, Any], created_by: str | None) -> dict[str, Any]: ...

    async def update_settings(self, project_id: str, job_id: str, new: dict[str, Any]) -> dict[str, Any]: ...

    async def control(self, project_id: str, job_id: str, action: str) -> dict[str, Any]: ...

    async def shutdown(self) -> None: ...
