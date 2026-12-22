"""Claude through the Anthropic Python SDK (imported only when a generator uses it).

Rows come back as JSON through structured outputs (``output_config.format``), so an answer either parses or stops
with ``schema_enforcement_failed``. Current models take no ``temperature``; diversity comes from the prompt grid.
Thinking cannot be turned off on them, so effort is ``low`` (bulk writing gains little from thinking, and it is billed
as output). Server-side refusal fallbacks are on, as for the assistant (``features/assistant/llm.py``). The SDK
retries rate limits and server errors itself.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.core.engines.data_generation.llm.base import Completion, LLMError

logger = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
EFFORT = "low"


class AnthropicClient:
    def __init__(self, api_key: str, model: str, timeout: float, retries: int = 3) -> None:
        import anthropic

        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=retries)

    def complete(self, system: str, user: str, max_tokens: int, json_schema: dict[str, object] | None) -> Completion:
        import anthropic

        output_config: dict[str, Any] = {"effort": EFFORT}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": output_config,
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        try:
            response = self._client.beta.messages.create(**params)
        except anthropic.AuthenticationError as exc:
            raise LLMError("The Claude API rejected the key", "settings.api_key") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError("The Claude API key may not use this model", "settings.model") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Unknown model {self.model!r}", "settings.model") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"The Claude API refused the request: {exc.message}", "settings.model") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError(
                "The Claude API is still rate limited after retries; try again later", "settings.model"
            ) from exc
        except anthropic.APIStatusError as exc:
            logger.warning("Claude API error %s (request %s)", exc.status_code, getattr(exc, "request_id", None))
            raise LLMError(f"The Claude API answered with an error ({exc.status_code})", "settings.model") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("The Claude API could not be reached", "settings.model") from exc
        text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
        usage = response.usage
        return Completion(
            text=text,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            stop_reason=response.stop_reason,
        )

    def close(self) -> None:
        self._client.close()
