"""Route dependency of the assistant: its service over the conversation tables, the running server's platform and the
model settings (Claude, or a local OpenAI-compatible server such as vLLM). Tests replace it with ``app.dependency_overrides``."""

from __future__ import annotations

from typing import Any

from backend.core.features.assistant import AssistantService, get_assistant_store
from backend.core.features.assistant.llm import anthropic_client, openai_client_factory
from backend.core.platform.config import settings

_clients: dict[tuple[str, float], Any] = {}
_local_clients: dict[tuple[str, str, float], Any] = {}


def _shared_client(api_key: str, timeout: float) -> Any:
    """One Claude client per key and timeout for the process (the key is already held by the settings; nothing is hashed or logged)."""
    cache_key = (api_key, timeout)
    if cache_key not in _clients:
        _clients.clear()
        _clients[cache_key] = anthropic_client(api_key, timeout)
    return _clients[cache_key]


def _local_client(base_url: str) -> Any:
    """A client factory for the local server at ``base_url`` that returns one shared client per URL, key and timeout
    (the service is built for every request; a client of its own each time would leak its connections)."""

    def make(api_key: str, timeout: float) -> Any:
        cache_key = (base_url, api_key, timeout)
        if cache_key not in _local_clients:
            _local_clients.clear()
            _local_clients[cache_key] = openai_client_factory(base_url)(api_key, timeout)
        return _local_clients[cache_key]

    return make


def get_assistant_service() -> AssistantService:
    """A service over the current stores (the Claude client is built on the first message, not here)."""
    from backend.api.routes.model_studio import get_model_studio_controller
    from backend.controllers.assistant_platform import AssistantPlatform
    from backend.core.engines.datasets.store import DatasetStore
    from backend.dependencies.controller import get_orchestrator

    datasets = DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)
    platform = AssistantPlatform(get_orchestrator(), datasets, get_model_studio_controller().store)
    local = settings.ASSISTANT_PROVIDER == "openai"
    base_url = settings.ASSISTANT_BASE_URL.strip()
    return AssistantService(
        get_assistant_store(),
        platform,
        (settings.ASSISTANT_API_KEY if local else settings.ANTHROPIC_API_KEY).get_secret_value(),
        settings.ASSISTANT_MODEL,
        settings.ASSISTANT_TIMEOUT_SECONDS,
        client_factory=_local_client(base_url) if local else _shared_client,
        provider=settings.ASSISTANT_PROVIDER,
        base_url=base_url,
    )
