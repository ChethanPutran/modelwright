"""A model behind the OpenAI chat API (``POST {base_url}/chat/completions``): vLLM, Ollama, llama.cpp server and many
hosted APIs. Retries rate limits and server errors with backoff; never follows redirects (the base URL was checked)."""

from __future__ import annotations

import logging
import time
from http import HTTPStatus
from typing import Any

import httpx

from backend.core.engines.data_generation.llm.base import Completion, LLMError

logger = logging.getLogger(__name__)

RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        temperature: float,
        json_mode: bool,
        timeout: float,
        retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.temperature = temperature
        self.json_mode = json_mode
        self.retries = retries
        self._http = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout, follow_redirects=False, transport=transport
        )

    def complete(self, system: str, user: str, max_tokens: int, json_schema: dict[str, object] | None) -> Completion:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(self.retries + 1):
            try:
                response = self._http.post("/chat/completions", json=body)
            except httpx.TimeoutException as exc:
                if attempt < self.retries:
                    time.sleep(2**attempt)
                    continue
                raise LLMError(f"The model server timed out ({exc.__class__.__name__})", "settings.base_url") from exc
            except httpx.HTTPError as exc:
                raise LLMError(
                    f"The model server could not be reached: {exc.__class__.__name__}", "settings.base_url"
                ) from exc
            if response.status_code in RETRY_STATUSES and attempt < self.retries:
                wait = float(response.headers.get("retry-after") or 2**attempt)
                time.sleep(min(wait, 60.0))
                continue
            return _completion(response)
        raise LLMError("The model server kept failing", "settings.base_url")  # unreachable: the loop returns or raises

    def close(self) -> None:
        self._http.close()


def _completion(response: httpx.Response) -> Completion:
    if response.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        raise LLMError(f"The model server refused the key ({response.status_code})", "settings.api_key")
    if response.status_code == HTTPStatus.NOT_FOUND:
        raise LLMError("The model server has no /chat/completions or no such model (404)", "settings.model")
    if response.is_redirect:
        raise LLMError("The model server answered with a redirect; give its final base URL", "settings.base_url")
    if response.status_code >= HTTPStatus.BAD_REQUEST:
        logger.warning("Model server error %s: %s", response.status_code, response.text[:300])
        raise LLMError(f"The model server answered with an error ({response.status_code})", "settings.model")
    try:
        data = response.json()
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise LLMError("The model server's answer is not an OpenAI chat completion", "settings.base_url") from exc
    usage = data.get("usage") or {}
    return Completion(
        text=str(text),
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        stop_reason=choice.get("finish_reason"),
    )
