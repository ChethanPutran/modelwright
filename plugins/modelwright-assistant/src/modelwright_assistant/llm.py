"""The model side of the assistant: the clients, the system prompt and the tool-use loop of one reply.

Two providers: Claude (Anthropic Python SDK, imported lazily) and any server that speaks the OpenAI chat API with tool
calls, such as a local vLLM (``OpenAICompatClient`` over httpx, ``reply_openai``). Both loops give the model the same
tools and system prompt.

The loop is the SDK's documented manual loop: send the conversation with the tools, run every ``tool_use`` block of
the answer through the ``Toolbox`` (read-only), send all results back in one user message, and stop when the model
answers without tools. Thinking is adaptive (the model's default); server-side refusal fallbacks are on
(``fallbacks="default"``), so a declined turn is retried on the fallback model inside the same call.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from typing import Any

import httpx

from backend.core.features.assistant import AssistantUnavailableError
from modelwright_assistant.tools import TOOLS, Toolbox, screen_list

logger = logging.getLogger(__name__)

MAX_TOKENS = 16_000
LOCAL_MAX_TOKENS = 4_096  # a local server's context is small; prompt plus this must fit it
MAX_TOOL_ROUNDS = 8
EFFORT = "medium"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
REFUSAL_TEXT = "I can't help with that request. Ask me about your pipeline, its runs or its data."
ROUNDS_TEXT = "I stopped after looking up a lot of data without reaching an answer. Try a narrower question."
DRAFT_TEXT = "Here is a draft. Check its settings before you accept its steps."  # out of rounds, with a draft attached

SYSTEM_PROMPT = f"""You are the assistant of Modelwright, a web platform where people build machine-learning \
pipelines on a canvas (data collection, preprocessing, tokenization, featurize, training, fine-tuning, evaluation, \
optimization, deployment, batch inference) and design model graphs in Model Studio.

You help the user of one project: explain why a step or run failed, describe what stages and settings exist, and \
draft pipeline steps for a goal. Ground every answer in the project's data through your tools rather than guessing; \
the stage catalog is the only source of stages and settings, so describe a stage before proposing its config.

You can read but never change anything. To suggest a change, attach a draft with propose_steps: the user sees it on \
the canvas and decides step by step; nothing is applied, run or deployed by you. Never say that you applied, ran, \
saved or deployed something. If a goal needs a stage the catalog lacks, say so plainly instead of inventing one.

Keep replies short and plain: a few sentences, no headings. End with suggest_followups when there are useful next \
questions. When a <page> is given, the user asked from that screen: "this" means what it shows, and ids in its path \
(a run, a dataset) are the ids your tools take. Say so when the tools cannot read what a screen shows. The canvas state sent with each message is the user's current pipeline; step ids in it are the ids to use \
for update or remove actions.

These are all the screens of the app (section of the sidebar, purpose). To say where something is, name one of them; \
before saying how to do something, call describe_screen with its name and use its steps and button names, never guessed \
ones.
{screen_list()}"""

ClientFactory = Callable[[str, float], Any]
# Streaming: ``emit("text", {"text": chunk})`` for each piece of the reply, ``emit("tool", {"name": ...})`` when a tool
# starts. A reply without an emitter is not streamed.
Emit = Callable[[str, dict[str, Any]], Awaitable[None]]


def anthropic_client(api_key: str, timeout: float) -> Any:
    """An async Anthropic client for the key; the SDK is imported only when the assistant is first used."""
    import anthropic

    return anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=2)


async def _create(client: Any, params: dict[str, Any]) -> Any:
    """One Messages API call; SDK errors become AssistantUnavailableError with a message safe to show."""
    import anthropic

    try:
        return await client.beta.messages.create(**params)
    except anthropic.AuthenticationError as exc:
        raise AssistantUnavailableError("The Claude API rejected the key (check ANTHROPIC_API_KEY)") from exc
    except anthropic.PermissionDeniedError as exc:
        raise AssistantUnavailableError("The Claude API key may not use this model") from exc
    except anthropic.NotFoundError as exc:
        raise AssistantUnavailableError(f"Unknown model {params.get('model')!r} (check ASSISTANT_MODEL)") from exc
    except anthropic.RateLimitError as exc:
        raise AssistantUnavailableError("The Claude API is rate limited; try again in a minute") from exc
    except anthropic.APIStatusError as exc:
        logger.warning("Claude API error %s (request %s)", exc.status_code, getattr(exc, "request_id", None))
        raise AssistantUnavailableError(f"The Claude API answered with an error ({exc.status_code})") from exc
    except anthropic.APIConnectionError as exc:
        raise AssistantUnavailableError("The Claude API could not be reached") from exc


async def _stream(client: Any, params: dict[str, Any], emit: Emit) -> Any:
    """One streamed Messages API call: text deltas go to ``emit``; returns the final message like ``_create``."""
    import anthropic

    try:
        async with client.beta.messages.stream(**params) as stream:
            async for text in stream.text_stream:
                await emit("text", {"text": text})
            return await stream.get_final_message()
    except anthropic.AuthenticationError as exc:
        raise AssistantUnavailableError("The Claude API rejected the key (check ANTHROPIC_API_KEY)") from exc
    except anthropic.PermissionDeniedError as exc:
        raise AssistantUnavailableError("The Claude API key may not use this model") from exc
    except anthropic.NotFoundError as exc:
        raise AssistantUnavailableError(f"Unknown model {params.get('model')!r} (check ASSISTANT_MODEL)") from exc
    except anthropic.RateLimitError as exc:
        raise AssistantUnavailableError("The Claude API is rate limited; try again in a minute") from exc
    except anthropic.APIStatusError as exc:
        logger.warning("Claude API error %s (request %s)", exc.status_code, getattr(exc, "request_id", None))
        raise AssistantUnavailableError(f"The Claude API answered with an error ({exc.status_code})") from exc
    except anthropic.APIConnectionError as exc:
        raise AssistantUnavailableError("The Claude API could not be reached") from exc


def _texts(content: list[Any]) -> str:
    return "\n\n".join(b.text for b in content if getattr(b, "type", None) == "text" and b.text).strip()


async def reply(
    client: Any, model: str, messages: list[dict[str, Any]], toolbox: Toolbox, emit: Emit | None = None
) -> str:
    """Run the tool loop for the last user message and return the reply text; ``toolbox`` keeps what the tools
    attached (proposals, evidence, suggestions). ``messages`` grows with the turns of this reply. With ``emit`` the
    text is streamed as it is written."""
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM_PROMPT,
        "tools": TOOLS,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": EFFORT},
        "cache_control": {"type": "ephemeral"},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }
    for _ in range(MAX_TOOL_ROUNDS):
        request = {**params, "messages": messages}
        response = await (_stream(client, request, emit) if emit else _create(client, request))
        stop = response.stop_reason
        if stop == "refusal":
            return REFUSAL_TEXT
        if stop == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue
        uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
        if stop != "tool_use" or not uses:
            text = _texts(response.content)
            if stop == "max_tokens":
                text = (text + "\n\n(The answer was cut off.)").strip()
            return text or "I have nothing to add."
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in uses:
            if emit:
                await emit("tool", {"name": block.name})
            content, is_error = await toolbox.run(block.name, block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    logger.info("Assistant reply stopped after %d tool rounds", MAX_TOOL_ROUNDS)
    return DRAFT_TEXT if toolbox.proposals else ROUNDS_TEXT


# --- a local model behind the OpenAI chat API (vLLM and others) ---------------------------------------------------

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

# Added to the system prompt of a local model: smaller models write the follow-up list into the answer instead of
# calling the tool, which leaves the UI's suggestion chips empty.
LOCAL_PROMPT_ADDENDUM = (
    "\n\nWhen you have finished answering, call suggest_followups with two or three short questions the user may "
    "want to ask next. Never write follow-up suggestions or a 'Suggest followups' list in your answer text: they go "
    "only through the tool."
)
FOLLOWUPS_REQUEST = "Suggest two or three short follow-up questions the user could ask next."
FOLLOWUPS_MAX_TOKENS = 300


class OpenAICompatClient:
    """The one call the loop needs from an OpenAI-compatible server: ``POST {base_url}/chat/completions``."""

    def __init__(
        self, base_url: str, api_key: str, timeout: float, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.base_url, headers=headers, timeout=timeout, transport=transport)

    async def chat(self, params: dict[str, Any]) -> dict[str, Any]:
        """The decoded answer; failures become AssistantUnavailableError with a message safe to show."""
        try:
            response = await self._http.post("/chat/completions", json=params)
        except httpx.ConnectTimeout as exc:  # nothing answered the connection: a firewall or another Docker network
            raise AssistantUnavailableError(
                f"The local model server at {self.base_url} could not be reached: the connection timed out "
                "(check ASSISTANT_BASE_URL; from Docker the backend container must share a network with the server "
                "or be allowed to reach its host port)"
            ) from exc
        except httpx.TimeoutException as exc:  # connected, but the reply is slow
            raise AssistantUnavailableError(f"The local model at {self.base_url} did not answer in time") from exc
        except httpx.TransportError as exc:
            raise AssistantUnavailableError(
                f"The local model server at {self.base_url} could not be reached (check ASSISTANT_BASE_URL)"
            ) from exc
        if response.status_code >= HTTPStatus.BAD_REQUEST:
            raise AssistantUnavailableError(_openai_error(response, params.get("model")))
        try:
            return dict(response.json())
        except ValueError as exc:
            raise AssistantUnavailableError(f"The local model at {self.base_url} did not answer with JSON") from exc

    async def chat_stream(self, params: dict[str, Any], emit: Emit) -> dict[str, Any]:
        """``chat`` with ``stream: true``: text deltas go to ``emit`` (reasoning in ``<think>`` is held back); returns the
        assembled answer in the same shape as ``chat``."""
        content = ""
        finish: str | None = None
        calls: dict[int, dict[str, Any]] = {}
        think = _ThinkFilter()
        try:
            async with self._http.stream("POST", "/chat/completions", json={**params, "stream": True}) as response:
                if response.status_code >= HTTPStatus.BAD_REQUEST:
                    await response.aread()
                    raise AssistantUnavailableError(_openai_error(response, params.get("model")))
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or line.strip() == "data: [DONE]":
                        continue
                    try:
                        choice = json.loads(line[5:])["choices"][0]
                    except (ValueError, KeyError, IndexError, TypeError) as exc:
                        raise AssistantUnavailableError(
                            "The local model server answered in an unexpected format"
                        ) from exc
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content += delta["content"]
                        if visible := think.feed(delta["content"]):
                            await emit("text", {"text": visible})
                    for fragment in delta.get("tool_calls") or []:
                        _merge_tool_call(calls, fragment)
                    finish = choice.get("finish_reason") or finish
        except httpx.TimeoutException as exc:
            raise AssistantUnavailableError(f"The local model at {self.base_url} did not answer in time") from exc
        except httpx.TransportError as exc:
            raise AssistantUnavailableError(
                f"The local model server at {self.base_url} could not be reached (check ASSISTANT_BASE_URL)"
            ) from exc
        if tail := think.flush():
            await emit("text", {"text": tail})
        message: dict[str, Any] = {"content": content}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        return {"choices": [{"message": message, "finish_reason": finish}]}


class _ThinkFilter:
    """Drops ``<think>...</think>`` from a stream of text chunks (a tag may be split between chunks)."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    def feed(self, chunk: str) -> str:
        """The part of ``chunk`` (with what was held back) that is visible."""
        self._buffer += chunk
        out = ""
        while True:
            tag = self.CLOSE if self._inside else self.OPEN
            index = self._buffer.find(tag)
            if index >= 0:
                if not self._inside:
                    out += self._buffer[:index]
                self._buffer = self._buffer[index + len(tag) :]
                self._inside = not self._inside
                continue
            keep = next((n for n in range(len(tag) - 1, 0, -1) if self._buffer.endswith(tag[:n])), 0)
            ready, self._buffer = self._buffer[: len(self._buffer) - keep], self._buffer[len(self._buffer) - keep :]
            return out + ("" if self._inside else ready)

    def flush(self) -> str:
        """What is still held back at the end of the stream (an unfinished tag is plain text)."""
        rest, self._buffer = self._buffer, ""
        return "" if self._inside else rest


def _merge_tool_call(calls: dict[int, dict[str, Any]], delta: dict[str, Any]) -> None:
    """Add one streamed tool-call fragment to the call it belongs to (by index)."""
    call = calls.setdefault(
        int(delta.get("index") or 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
    )
    if delta.get("id"):
        call["id"] = delta["id"]
    function = delta.get("function") or {}
    call["function"]["name"] += function.get("name") or ""
    call["function"]["arguments"] += function.get("arguments") or ""


def _openai_error(response: httpx.Response, model: Any) -> str:
    """A readable message for an error answer; the server's own text is added (it never holds our key)."""
    status = response.status_code
    try:
        detail = str((response.json().get("error") or {}).get("message") or response.json().get("message") or "")
    except (ValueError, AttributeError):
        detail = response.text
    detail = detail.strip()[:300]
    if status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        return "The local model server rejected the key (check ASSISTANT_API_KEY)"
    if status == HTTPStatus.NOT_FOUND:
        return f"The local model server has no model {model!r} (set ASSISTANT_MODEL to a name from its /v1/models)"
    if status == HTTPStatus.TOO_MANY_REQUESTS:
        return "The local model server is busy; try again in a minute"
    if status == HTTPStatus.BAD_REQUEST and "tool" in detail.lower():
        return (
            f"The local model server cannot use tools: {detail} "
            "(vLLM needs --enable-auto-tool-choice and a --tool-call-parser)"
        )
    logger.warning("Local model server answered %s: %s", status, detail)
    suffix = f": {detail}" if detail else ""
    return f"The local model server answered with an error ({status}){suffix}"


def openai_client_factory(base_url: str) -> ClientFactory:
    """A ``ClientFactory`` for the server at ``base_url`` (the API key argument may be empty)."""

    def make(api_key: str, timeout: float) -> OpenAICompatClient:
        return OpenAICompatClient(base_url, api_key, timeout)

    return make


def _function_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
        }
        for t in TOOLS
    ]


def _arguments(call: dict[str, Any]) -> dict[str, Any]:
    """The tool call's arguments; text that is not a JSON object becomes empty and the tool answers "invalid input"."""
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


async def _force_followups(client: Any, model: str, chat: list[dict[str, Any]], answer: str, toolbox: Toolbox) -> None:
    """One extra call that must answer with ``suggest_followups`` (a named tool choice, so the arguments are valid
    JSON). The chips are optional: when the server or the model cannot do it, the reply is still returned."""
    tool = [t for t in _function_tools() if t["function"]["name"] == "suggest_followups"]
    params = {
        "model": model,
        "max_tokens": FOLLOWUPS_MAX_TOKENS,
        "tools": tool,
        "tool_choice": {"type": "function", "function": {"name": "suggest_followups"}},
        "messages": [*chat, {"role": "assistant", "content": answer}, {"role": "user", "content": FOLLOWUPS_REQUEST}],
    }
    try:
        response = await client.chat(params)
        call = response["choices"][0]["message"]["tool_calls"][0]
    except (AssistantUnavailableError, KeyError, IndexError, TypeError) as exc:
        logger.info("No follow-up suggestions from the local model: %s", exc)
        return
    await toolbox.run("suggest_followups", _arguments(call))


async def reply_openai(
    client: Any, model: str, messages: list[dict[str, Any]], toolbox: Toolbox, emit: Emit | None = None
) -> str:
    """``reply`` for an OpenAI-compatible server: the same tools and loop, in the chat-completions format."""
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": LOCAL_MAX_TOKENS,
        "tools": _function_tools(),
        "tool_choice": "auto",
    }
    chat = [{"role": "system", "content": SYSTEM_PROMPT + LOCAL_PROMPT_ADDENDUM}, *messages]
    for _ in range(MAX_TOOL_ROUNDS):
        request = {**params, "messages": chat}
        response = await (client.chat_stream(request, emit) if emit else client.chat(request))
        try:
            choice = response["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AssistantUnavailableError("The local model server answered in an unexpected format") from exc
        finish = choice.get("finish_reason")
        calls = message.get("tool_calls") or []
        content = message.get("content") or ""
        if not calls:
            if finish == "content_filter":
                return REFUSAL_TEXT
            text = _THINK.sub("", content).strip()
            if finish == "length":
                text = (text + "\n\n(The answer was cut off.)").strip()
            elif text and not toolbox.suggestions:
                await _force_followups(client, model, chat, text, toolbox)
            return text or "I have nothing to add."
        chat.append({"role": "assistant", "content": content, "tool_calls": calls})
        for call in calls:
            name = str((call.get("function") or {}).get("name") or "")
            if emit:
                await emit("tool", {"name": name})
            result, is_error = await toolbox.run(name, _arguments(call))
            chat.append(
                {"role": "tool", "tool_call_id": call.get("id"), "content": f"Error: {result}" if is_error else result}
            )
    logger.info("Assistant reply stopped after %d tool rounds", MAX_TOOL_ROUNDS)
    return DRAFT_TEXT if toolbox.proposals else ROUNDS_TEXT
