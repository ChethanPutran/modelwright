"""Route dependency of the assistant: its service over the conversation tables, the running server's platform and the
Claude settings. Tests replace it with ``app.dependency_overrides``."""

from __future__ import annotations

import hashlib
from typing import Any

from backend.core.features.assistant import AssistantService, get_assistant_store
from backend.core.features.assistant.llm import anthropic_client
from backend.core.platform.config import settings

_clients: dict[str, Any] = {}


def _shared_client(api_key: str, timeout: float) -> Any:
    """One Claude client per key and timeout for the process (keyed by a hash, so the key is not kept twice)."""
    cache_key = f"{hashlib.sha256(api_key.encode()).hexdigest()}:{timeout}"
    if cache_key not in _clients:
        _clients.clear()
        _clients[cache_key] = anthropic_client(api_key, timeout)
    return _clients[cache_key]


def get_assistant_service() -> AssistantService:
    """A service over the current stores (the Claude client is built on the first message, not here)."""
    from backend.api.routes.model_studio import get_model_studio_controller
    from backend.controllers.assistant_platform import AssistantPlatform
    from backend.core.engines.datasets.store import DatasetStore
    from backend.dependencies.controller import get_orchestrator

    datasets = DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)
    platform = AssistantPlatform(get_orchestrator(), datasets, get_model_studio_controller().store)
    return AssistantService(
        get_assistant_store(),
        platform,
        settings.ANTHROPIC_API_KEY.get_secret_value(),
        settings.ASSISTANT_MODEL,
        settings.ASSISTANT_TIMEOUT_SECONDS,
        client_factory=_shared_client,
    )
