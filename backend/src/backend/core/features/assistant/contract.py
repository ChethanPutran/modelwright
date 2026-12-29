"""What the API routes need of the assistant plugin."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from backend.core.features.assistant.store import AssistantStore

ASSISTANT = "assistant"  # the feature's id; its service is made from the store, the platform and an ``AssistantModel``


class AssistantNotConfiguredError(RuntimeError):
    """No Claude API key (ANTHROPIC_API_KEY) or local model URL (ASSISTANT_BASE_URL) is set."""


class AssistantUnavailableError(RuntimeError):
    """The model could not answer (network, rate limit, server error, timeout)."""


@dataclass(frozen=True)
class AssistantModel:
    """The model that answers, from the settings: Claude, or a local OpenAI-compatible server at ``base_url``."""

    provider: str
    name: str
    timeout_seconds: float
    api_key: str = field(default="", repr=False)
    base_url: str = ""


class AssistantService(Protocol):
    """The operations on conversations. ``send`` and ``stream`` raise ``AssistantNotConfiguredError`` or
    ``AssistantUnavailableError`` when no model answers."""

    store: AssistantStore

    async def start(self, project_id: str, context: dict[str, Any], user_id: str | None) -> dict[str, Any]: ...

    async def get(self, project_id: str, conversation_id: str) -> dict[str, Any]: ...

    async def send(
        self, project_id: str, conversation_id: str, text: str, context: dict[str, Any], focus_step: str | None
    ) -> dict[str, Any]: ...

    async def stream(
        self, project_id: str, conversation_id: str, text: str, context: dict[str, Any], focus_step: str | None
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]: ...

    async def decide(
        self, project_id: str, conversation_id: str, proposal_id: str, status: str, applied_step_ids: list[str] | None
    ) -> dict[str, Any]: ...
