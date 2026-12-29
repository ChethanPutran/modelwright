"""What the API routes and the scheduler need of the automations plugin."""

from __future__ import annotations

import builtins
from datetime import datetime
from typing import Any, Protocol

from backend.core.features.automations.store import AutomationStore

AUTOMATIONS = "automations"  # the feature's id; its service is made from the store and the platform
RUN_AS = "project automation account"  # who an automation's runs belong to


class AutomationError(ValueError):
    """The automation cannot be saved as written; the message says what to fix."""


class AutomationService(Protocol):
    """The operations on automations. Those that change one raise ``AutomationError`` with the reason."""

    store: AutomationStore

    def catalog(self) -> dict[str, Any]: ...

    def templates(self) -> builtins.list[dict[str, Any]]: ...

    async def tick(self, now: datetime | None = None) -> int: ...

    async def list(self, project_id: str) -> builtins.list[dict[str, Any]]: ...

    async def get(self, project_id: str, automation_id: str) -> dict[str, Any]: ...

    async def create(self, project_id: str, body: dict[str, Any], actor: dict[str, Any] | None) -> dict[str, Any]: ...

    async def save(self, project_id: str, automation_id: str, body: dict[str, Any]) -> dict[str, Any]: ...

    async def toggle(self, project_id: str, automation_id: str, enabled: bool) -> dict[str, Any]: ...

    async def delete(self, project_id: str, automation_id: str) -> None: ...

    async def run_now(self, project_id: str, automation_id: str) -> dict[str, Any]: ...

    async def runs(self, project_id: str, automation_id: str, limit: int, cursor: str | None) -> dict[str, Any]: ...
