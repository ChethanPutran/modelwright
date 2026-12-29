"""The assistant's operations behind the API: start a conversation, read one, send a message (the model's reply with
its proposals, evidence and suggestions) and record what the user did with a proposal."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from backend.core.features.assistant import AssistantModel, AssistantNotConfiguredError, AssistantUnavailableError
from backend.core.features.assistant.platform import Platform
from backend.core.features.assistant.store import MESSAGE_PREFIX, AssistantStore, new_id
from modelwright_assistant import llm
from modelwright_assistant.tools import Toolbox

logger = logging.getLogger(__name__)

MAX_CANVAS_CHARS = 30_000
DEFAULT_PIPELINE_NAME = "Pipeline Canvas"
PAGE_CONVERSATION_TITLE = "Workspace chat"  # it follows the user from screen to screen, so no screen names it


class AssistantService:
    """Conversations of one store, answered by Claude or a local model over a read-only view of the platform."""

    def __init__(
        self,
        store: AssistantStore,
        platform: Platform,
        api_key: str,
        model: str,
        timeout_seconds: float,
        client_factory: llm.ClientFactory = llm.anthropic_client,
        *,
        provider: str = "anthropic",
        base_url: str = "",
    ) -> None:
        self.store = store
        self.platform = platform
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._client_factory = client_factory
        self.provider = provider
        self.base_url = base_url
        self._client: Any = None

    @property
    def local(self) -> bool:
        """Whether a local OpenAI-compatible server answers (``ASSISTANT_PROVIDER=openai``), not Claude."""
        return self.provider == "openai"

    @property
    def configured(self) -> bool:
        return bool(self.base_url) if self.local else bool(self._api_key)

    def _llm(self) -> Any:
        if not self.configured:
            raise AssistantNotConfiguredError(
                "The assistant is not configured: set ASSISTANT_BASE_URL in backend/.env and restart the API"
                if self.local
                else "The assistant is not configured: set ANTHROPIC_API_KEY in backend/.env and restart the API"
            )
        if self._client is None:
            self._client = self._client_factory(self._api_key, float(self.timeout_seconds))
        return self._client

    async def _title(self, project_id: str, context: dict[str, Any]) -> str:
        if context.get("kind") == "model_graph":
            graph = await self.platform.graph(project_id, context["graph_id"]) if context.get("graph_id") else None
            return f"{(graph or {}).get('name') or 'Model graph'} · model graph"
        if context.get("kind") == "page":
            return PAGE_CONVERSATION_TITLE
        name = (context.get("pipeline") or {}).get("name") or DEFAULT_PIPELINE_NAME
        return f"{name} · new pipeline"

    async def start(self, project_id: str, context: dict[str, Any], user_id: str | None) -> dict[str, Any]:
        return await self.store.create(project_id, await self._title(project_id, context), context, user_id)

    async def get(self, project_id: str, conversation_id: str) -> dict[str, Any]:
        return await self.store.get(project_id, conversation_id)

    async def send(
        self,
        project_id: str,
        conversation_id: str,
        text: str,
        context: dict[str, Any],
        focus_step: str | None,
        emit: llm.Emit | None = None,
    ) -> dict[str, Any]:
        """Store the user message and the model's reply; returns the reply. Nothing is stored when the model fails.
        With ``emit`` the reply's text and tool starts are reported as they happen (see ``stream``)."""
        client = self._llm()  # not configured: fail before anything is stored
        conversation = await self.store.get(project_id, conversation_id)
        toolbox = Toolbox(self.platform, project_id, context)
        messages = _history(conversation["messages"])
        messages.append({"role": "user", "content": _user_turn(text, context, focus_step)})
        try:
            reply = llm.reply_openai if self.local else llm.reply
            answer = await asyncio.wait_for(reply(client, self.model, messages, toolbox, emit), self.timeout_seconds)
        except TimeoutError as exc:
            raise AssistantUnavailableError(
                f"The assistant took longer than {self.timeout_seconds:g} s; try a narrower question"
            ) from exc
        now = datetime.now(UTC)
        user = {"id": new_id(MESSAGE_PREFIX), "role": "user", "text": text, "created_at": now}
        assistant = {
            "id": new_id(MESSAGE_PREFIX),
            "role": "assistant",
            "text": answer,
            "created_at": now,
            "proposals": toolbox.proposals,
            "based_on": toolbox.based_on,
            "suggestions": toolbox.suggestions,
        }
        stored = await self.store.add_messages(project_id, conversation_id, [user, assistant], context)
        return stored[-1]

    async def stream(
        self, project_id: str, conversation_id: str, text: str, context: dict[str, Any], focus_step: str | None
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """The reply as events ``("text", {text})``, ``("tool", {name})`` and last ``("message", {...})`` or
        ``("error", {status, detail})``. A missing key or conversation raises here, before the first event, so the route
        can still answer with a status code. Closing the iterator (a client that left) cancels the reply."""
        self._llm()
        await self.store.get(project_id, conversation_id)
        return self._events(project_id, conversation_id, text, context, focus_step)

    async def _events(
        self, project_id: str, conversation_id: str, text: str, context: dict[str, Any], focus_step: str | None
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        async def emit(kind: str, payload: dict[str, Any]) -> None:
            await queue.put((kind, payload))

        async def work() -> None:
            try:
                message = await self.send(project_id, conversation_id, text, context, focus_step, emit)
                await queue.put(("message", message))
            except (AssistantUnavailableError, AssistantNotConfiguredError) as exc:
                await queue.put(("error", {"status": 502, "detail": str(exc)}))
            except Exception:
                logger.exception("Streamed assistant reply failed")
                await queue.put(("error", {"status": 500, "detail": "The assistant failed; see the server log"}))
            finally:
                await queue.put(None)

        task = asyncio.create_task(work(), name=f"assistant-{conversation_id}")
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def decide(
        self, project_id: str, conversation_id: str, proposal_id: str, status: str, applied_step_ids: list[str] | None
    ) -> dict[str, Any]:
        changes: dict[str, Any] = {"status": status}
        if applied_step_ids is not None:
            changes["applied_step_ids"] = list(dict.fromkeys(applied_step_ids))
        return await self.store.update_proposal(project_id, conversation_id, proposal_id, changes)


def _proposal_note(proposal: dict[str, Any]) -> str:
    steps = ", ".join(f"{s.get('id')} ({s.get('type')}, {s.get('action')})" for s in proposal.get("steps") or [])
    applied = proposal.get("applied_step_ids") or []
    return (
        f"[draft {proposal.get('id')} '{proposal.get('title')}' ({proposal.get('kind')}): {steps}; "
        f"status {proposal.get('status')}{'; accepted: ' + ', '.join(applied) if applied else ''}]"
    )


def _history(stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Earlier turns as plain text; an assistant turn notes its drafts and what the user did with them."""
    out = []
    for message in stored:
        text = message["text"]
        if message["role"] == "assistant" and message.get("proposals"):
            text = text + "\n\n" + "\n".join(_proposal_note(p) for p in message["proposals"])
        out.append({"role": message["role"], "content": text})
    return out


def _user_turn(text: str, context: dict[str, Any], focus_step: str | None) -> str:
    canvas = json.dumps(
        {
            "kind": context.get("kind"),
            "pipeline": context.get("pipeline"),
            "graph_id": context.get("graph_id"),
            "dataset_ids": context.get("dataset_ids"),
        },
        default=str,
    )
    if len(canvas) > MAX_CANVAS_CHARS:
        canvas = canvas[:MAX_CANVAS_CHARS] + " …(truncated)"
    page = f"<page>{json.dumps(context['page'])}</page>\n" if context.get("page") else ""
    focus = f"\n<focus_step>{focus_step}</focus_step>" if focus_step else ""
    return f"{page}<canvas>{canvas}</canvas>{focus}\n\n{text}"


_clients: dict[tuple[str, float], Any] = {}
_local_clients: dict[tuple[str, str, float], Any] = {}


def _shared_client(api_key: str, timeout: float) -> Any:
    """One Claude client per key and timeout for the process (the key is already held by the settings; nothing is
    hashed or logged)."""
    cache_key = (api_key, timeout)
    if cache_key not in _clients:
        _clients.clear()
        _clients[cache_key] = llm.anthropic_client(api_key, timeout)
    return _clients[cache_key]


def _local_client(base_url: str) -> llm.ClientFactory:
    """A client factory for the local server at ``base_url`` that returns one shared client per URL, key and timeout
    (the service is built for every request; a client of its own each time would leak its connections)."""

    def make(api_key: str, timeout: float) -> Any:
        cache_key = (base_url, api_key, timeout)
        if cache_key not in _local_clients:
            _local_clients.clear()
            _local_clients[cache_key] = llm.openai_client_factory(base_url)(api_key, timeout)
        return _local_clients[cache_key]

    return make


def make_service(store: AssistantStore, platform: Platform, model: AssistantModel) -> AssistantService:
    """The service of one request, answering with the configured model."""
    return AssistantService(
        store,
        platform,
        model.api_key,
        model.name,
        model.timeout_seconds,
        client_factory=_local_client(model.base_url) if model.provider == "openai" else _shared_client,
        provider=model.provider,
        base_url=model.base_url,
    )
