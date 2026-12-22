"""Run a generator: generate the rows, then pass them through the verifier chain; count what each verifier dropped."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from backend.core.engines.data_generation.config import MAX_ROWS_PER_RUN
from backend.core.engines.data_generation.document import ParsedGenerator
from backend.core.engines.data_generation.keys import row_key
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    records: list[GeneratedRecord]
    generated: int
    dropped: dict[str, int] = field(default_factory=dict)  # "verifier:reason" -> rows
    metrics: dict[str, Any] = field(default_factory=dict)  # verifier id -> its metrics
    generation: dict[str, Any] = field(default_factory=dict)  # what the kind measured: requests, tokens, cost, stop

    def funnel(self) -> dict[str, Any]:
        return {"generated": self.generated, "kept": len(self.records), "dropped": dict(self.dropped)}


def generate(parsed: ParsedGenerator, rows: int, ctx: GenerationContext) -> GenerationResult:
    """``rows`` records of the generator, then its verifier chain; GeneratorError on a bad row count."""
    if not 1 <= rows <= MAX_ROWS_PER_RUN:
        raise GeneratorError(f"Rows must be between 1 and {MAX_ROWS_PER_RUN:,}", "rows")
    if parsed.kind.generate is None:
        raise GeneratorError(f"{parsed.kind.name} is not available yet", "kind")
    records = list(parsed.kind.generate(parsed.settings, rows, ctx))
    result = GenerationResult(records=records, generated=len(records) + sum(ctx.rejected.values()))
    for reason, count in ctx.rejected.items():
        result.dropped[f"generator:{reason}"] = count
    if parsed.document.exclusions:
        excluded = set(parsed.document.exclusions)
        result.records = [r for r in result.records if row_key(r.fields) not in excluded]
        if len(result.records) < len(records):
            result.dropped["excluded:marked_bad"] = len(records) - len(result.records)
    result.generation = dict(ctx.metrics)
    for verifier, settings in parsed.verifiers:
        ctx.checkpoint()
        outcome = verifier.check(result.records, settings, ctx)
        result.records = outcome.kept
        for reason, count in outcome.dropped.items():
            result.dropped[f"{verifier.id}:{reason}"] = result.dropped.get(f"{verifier.id}:{reason}", 0) + count
        if outcome.metrics:
            result.metrics[verifier.id] = outcome.metrics
    logger.info("Generator %s: %d generated, %d kept", parsed.kind.id, result.generated, len(result.records))
    return result
