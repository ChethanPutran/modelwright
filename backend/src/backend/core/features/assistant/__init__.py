"""Assistant (d21 "Assistant"): a chat on the Pipeline Canvas and in Model Studio that explains problems and drafts
pipeline steps, answered by Claude (Anthropic Python SDK) or a local OpenAI-compatible model such as vLLM, with read-only tools over the caller's project.

Modules: ``store`` (conversation and message tables), ``platform`` (what the assistant reads from the rest of the
platform), ``tools`` (the tool definitions and their read-only execution, proposal checks against the stage catalog),
``llm`` (the client, system prompt and tool loop), ``service`` (the API's operations). Proposals are data: the user
applies them on the canvas; the assistant never writes, runs or deploys anything.
"""

from backend.core.features.assistant.llm import AssistantNotConfiguredError, AssistantUnavailableError
from backend.core.features.assistant.platform import Platform
from backend.core.features.assistant.service import AssistantService
from backend.core.features.assistant.store import (
    AssistantStore,
    ConversationNotFoundError,
    ProposalNotFoundError,
    get_assistant_store,
    reset_assistant_store,
)
from backend.core.features.assistant.tools import TOOLS, Toolbox

__all__ = [
    "TOOLS",
    "AssistantNotConfiguredError",
    "AssistantService",
    "AssistantStore",
    "AssistantUnavailableError",
    "ConversationNotFoundError",
    "Platform",
    "ProposalNotFoundError",
    "Toolbox",
    "get_assistant_store",
    "reset_assistant_store",
]
