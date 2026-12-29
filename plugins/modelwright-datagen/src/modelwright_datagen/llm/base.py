"""The one call text kinds need from a language model, what it cost, and a cap on what a run may spend."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

from backend.core.engines.data_generation.records import GeneratorError


class LLMError(GeneratorError):
    """The model could not answer (bad key, unknown model, network, rate limit after retries); safe to show."""


@dataclass(frozen=True)
class Completion:
    """The text of one answer and the tokens it was billed for (output includes any thinking tokens)."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int, json_schema: dict[str, object] | None) -> Completion:
        """One answer to ``user`` under ``system``; ``json_schema`` asks for JSON of that shape when the backend can
        enforce it. Raises LLMError."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Pricing:
    """Price per million tokens, in the user's currency (the kind's settings)."""

    input_per_million: float = 0.0
    output_per_million: float = 0.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_million + output_tokens * self.output_per_million) / 1_000_000


class Budget:
    """A hard spending cap: a request is sent only when its worst case (prompt plus ``max_tokens``) still fits, so the
    run never spends more than ``limit``. Thread-safe: requests may run in parallel."""

    def __init__(self, pricing: Pricing, limit: float | None) -> None:
        self.pricing = pricing
        self.limit = limit
        self.spent = 0.0
        self._reserved = 0.0
        self._lock = threading.Lock()

    def reserve(self, input_tokens: int, max_tokens: int) -> float | None:
        """The amount held for one request, or None when it might exceed the cap."""
        worst = self.pricing.cost(input_tokens, max_tokens)
        with self._lock:
            if self.limit is not None and self.spent + self._reserved + worst > self.limit:
                return None
            self._reserved += worst
            return worst

    def settle(self, held: float, completion: Completion | None) -> float:
        """Release ``held`` and charge what the answer really cost (nothing for a cached or failed one)."""
        actual = self.pricing.cost(completion.input_tokens, completion.output_tokens) if completion else 0.0
        with self._lock:
            self._reserved -= held
            self.spent += actual
        return actual
