"""What the API routes, the demo seed and the data jobs need of the labeling plugin."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from backend.core.features.labeling.store import LabelingStore

LABELING = "labeling"  # the feature's id; its jobs are ``suggestions`` and ``dataset_version``
User = tuple[str, str]  # (id, display name)


class LabelingService(Protocol):
    """The operations on labeling tasks; each raises ``LabelingError`` with the reason when it cannot be done."""

    store: LabelingStore

    async def create(self, project_id: str, body: dict[str, Any], user: User) -> dict[str, Any]: ...

    async def list_tasks(self, project_id: str) -> list[dict[str, Any]]: ...

    async def get(self, project_id: str, task_id: str) -> dict[str, Any]: ...

    async def update(self, project_id: str, task_id: str, changes: dict[str, Any]) -> dict[str, Any]: ...

    async def delete(self, project_id: str, task_id: str) -> dict[str, Any]: ...

    async def queue(
        self, project_id: str, task_id: str, user_id: str, limit: int, cursor: str | None
    ) -> dict[str, Any]: ...

    async def item(self, project_id: str, task_id: str, item_id: str) -> dict[str, Any]: ...

    async def content(
        self, project_id: str, task_id: str, item_id: str, thumb: int | None
    ) -> tuple[Path | bytes, str]: ...

    async def annotate(
        self, project_id: str, task_id: str, item_id: str, user: User, label: str, boxes: list[dict[str, Any]]
    ) -> dict[str, Any]: ...

    async def delete_annotation(self, project_id: str, task_id: str, annotation_id: str, user_id: str) -> None: ...

    async def skip(self, project_id: str, task_id: str, item_id: str, user_id: str) -> None: ...

    async def disagreements(self, project_id: str, task_id: str, limit: int, cursor: str | None) -> dict[str, Any]: ...

    async def export(self, project_id: str, task_id: str, fmt: str) -> tuple[bytes, str, str]: ...

    async def save_version(self, project_id: str, task_id: str, note: str, rule: str, user: User) -> dict[str, Any]: ...
