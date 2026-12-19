"""The Claude side of the assistant: the client (Anthropic Python SDK, imported lazily), the system prompt and the
tool-use loop of one reply.

The loop is the SDK's documented manual loop: send the conversation with the tools, run every ``tool_use`` block of
the answer through the ``Toolbox`` (read-only), send all results back in one user message, and stop when the model
answers without tools. Thinking is adaptive (the model's default); server-side refusal fallbacks are on
(``fallbacks="default"``), so a declined turn is retried on the fallback model inside the same call.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from backend.core.features.assistant.tools import TOOLS, Toolbox

logger = logging.getLogger(__name__)

MAX_TOKENS = 16_000
MAX_TOOL_ROUNDS = 8
EFFORT = "medium"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
REFUSAL_TEXT = "I can't help with that request. Ask me about your pipeline, its runs or its data."
ROUNDS_TEXT = "I stopped after looking up a lot of data without reaching an answer. Try a narrower question."

SYSTEM_PROMPT = """You are the assistant of Modelwright, a web platform where people build machine-learning \
pipelines on a canvas (data collection, preprocessing, tokenization, featurize, training, fine-tuning, evaluation, \
optimization, deployment, batch inference) and design model graphs in Model Studio.

You help the user of one project: explain why a step or run failed, describe what stages and settings exist, and \
draft pipeline steps for a goal. Ground every answer in the project's data through your tools rather than guessing; \
the stage catalog is the only source of stages and settings, so describe a stage before proposing its config.

You can read but never change anything. To suggest a change, attach a draft with propose_steps: the user sees it on \
the canvas and decides step by step; nothing is applied, run or deployed by you. Never say that you applied, ran, \
saved or deployed something. If a goal needs a stage the catalog lacks, say so plainly instead of inventing one.

Keep replies short and plain: a few sentences, no headings. End with suggest_followups when there are useful next \
questions. The canvas state sent with each message is the user's current pipeline; step ids in it are the ids to use \
for update or remove actions."""

ClientFactory = Callable[[str, float], Any]


class AssistantNotConfiguredError(RuntimeError):
    """No Claude API key is set (ANTHROPIC_API_KEY)."""


class AssistantUnavailableError(RuntimeError):
    """The Claude API could not answer (network, rate limit, server error, timeout)."""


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


def _texts(content: list[Any]) -> str:
    return "\n\n".join(b.text for b in content if getattr(b, "type", None) == "text" and b.text).strip()


async def reply(client: Any, model: str, messages: list[dict[str, Any]], toolbox: Toolbox) -> str:
    """Run the tool loop for the last user message and return the reply text; ``toolbox`` keeps what the tools
    attached (proposals, evidence, suggestions). ``messages`` grows with the turns of this reply."""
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
        response = await _create(client, {**params, "messages": messages})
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
            content, is_error = await toolbox.run(block.name, block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    logger.info("Assistant reply stopped after %d tool rounds", MAX_TOOL_ROUNDS)
    return ROUNDS_TEXT
