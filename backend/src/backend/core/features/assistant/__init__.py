"""Assistant (d21 "Assistant"), the part every install has: the conversation and message tables with their store, what the
assistant may read of the platform, and the interface of the service the routes call. The assistant itself (the model
clients, the system prompt, the tools) is the plugin ``plugins/modelwright-assistant`` (D27 §4.4), registered as the
feature ``assistant``, so sending a project's data to an outside model is installed on purpose.

Conversations stay in the database while the plugin is not installed. Modules: ``store`` (tables, persistence),
``platform`` (the read-only protocol) and ``contract`` (the service's interface and errors).
"""

from backend.core.features.assistant.contract import (
    ASSISTANT,
    AssistantModel,
    AssistantNotConfiguredError,
    AssistantService,
    AssistantUnavailableError,
)
from backend.core.features.assistant.platform import Platform
from backend.core.features.assistant.store import (
    AssistantStore,
    ConversationNotFoundError,
    ProposalNotFoundError,
    get_assistant_store,
    reset_assistant_store,
)

__all__ = [
    "ASSISTANT",
    "AssistantModel",
    "AssistantNotConfiguredError",
    "AssistantService",
    "AssistantStore",
    "AssistantUnavailableError",
    "ConversationNotFoundError",
    "Platform",
    "ProposalNotFoundError",
    "get_assistant_store",
    "reset_assistant_store",
]
