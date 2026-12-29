"""Route dependency of the assistant: the plugin's service over the conversation tables, the running server's platform and
the model settings (Claude, or a local OpenAI-compatible server such as vLLM). Tests replace it with
``app.dependency_overrides``."""

from __future__ import annotations

from backend.core.features.assistant import ASSISTANT, AssistantModel, AssistantService, get_assistant_store
from backend.core.platform.config import settings
from backend.dependencies.features import require_feature


def assistant_model() -> AssistantModel:
    """The model the settings name; the key and URL are empty while it is not configured."""
    local = settings.ASSISTANT_PROVIDER == "openai"
    return AssistantModel(
        provider=settings.ASSISTANT_PROVIDER,
        name=settings.ASSISTANT_MODEL,
        timeout_seconds=settings.ASSISTANT_TIMEOUT_SECONDS,
        api_key=(settings.ASSISTANT_API_KEY if local else settings.ANTHROPIC_API_KEY).get_secret_value(),
        base_url=settings.ASSISTANT_BASE_URL.strip(),
    )


def get_assistant_service() -> AssistantService:
    """A service over the current stores (its model client is built on the first message, not here); 501 naming the
    plugin when it is not installed."""
    feature = require_feature(ASSISTANT)
    from backend.api.routes.model_studio import get_model_studio_controller
    from backend.controllers.assistant_platform import AssistantPlatform
    from backend.core.engines.datasets.store import DatasetStore
    from backend.dependencies.controller import get_orchestrator

    datasets = DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)
    platform = AssistantPlatform(get_orchestrator(), datasets, get_model_studio_controller().store)
    service: AssistantService = feature.service(get_assistant_store(), platform, assistant_model())
    return service
