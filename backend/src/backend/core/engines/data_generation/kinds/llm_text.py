"""Text written by a language model (D25 §5): labelled examples for classification, or prompt/response pairs.

Diversity comes from a prompt grid: every request takes one cell of topics x styles (x labels for classification),
visited in a seeded order, plus a few of the user's own examples. For classification the label comes from the cell,
not from the model, so a row's label is what the model was asked to write. Answers are JSON (``{"rows": [...]}``),
parsed and checked field by field; rows that do not fit are counted as rejected.

Cost is capped: each request is sent only when its worst case still fits under the cap (the run's, else the
generator's), so a run stops before it would overspend and keeps the rows it has. Answers are cached by request,
so a preview repeated with the same settings and seed, or a run started again, does not pay twice.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.llm.base import Budget, Completion, LLMClient, LLMError, Pricing
from backend.core.engines.data_generation.llm.cache import ResponseCache, request_key
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError

logger = logging.getLogger(__name__)

SECRET_REFERENCE = re.compile(r"^secret://[A-Z][A-Z0-9_]*$")  # tenancy/secrets/runtime.py REFERENCE_PREFIX + NAME
LABEL_MEANING = re.compile(r"^\s*([\w-]+)\s*:\s*(.+)$")
CHARS_PER_TOKEN = 3  # a cautious estimate of prompt tokens before the server counts them
MIN_LABELS = 2
MAX_ATTEMPT_FACTOR = 2  # requests allowed per needed request, for answers that yield fewer rows than asked
TERMS_WARNING = (
    "Some providers' terms forbid using a model's output to train a competing model; check yours before training on "
    "these rows. Claude Opus 5.6 needs an organisation with 30-day data retention."
)
SYSTEM_PROMPT = (
    "You write synthetic examples for a machine-learning training dataset. Each example must be realistic, "
    "self-contained and different from the others and from any example you are shown. Never mention that the text "
    "is synthetic or generated, and never add commentary. Answer only with the JSON object asked for."
)


class FewShot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4000)
    label: str = ""


class LLMTextSettings(KindSettings):
    backend: Literal["anthropic", "openai_compatible"] = Field(
        default="anthropic",
        json_schema_extra={
            "label": "Model provider",
            "type": "select",
            "options": [
                {"value": "anthropic", "label": "Claude (Anthropic API)"},
                {"value": "openai_compatible", "label": "OpenAI-compatible server (vLLM, Ollama, hosted APIs)"},
                {
                    "value": "platform",
                    "label": "A model trained in Modelwright",
                    "disabled": True,
                    "note": "Coming soon (D25 phase 2 follow-up)",
                },
            ],
        },
    )
    model: str = Field(
        default="claude-opus-5-6", min_length=1, max_length=200, json_schema_extra={"label": "Model", "type": "text"}
    )
    base_url: str = Field(
        default="",
        max_length=500,
        description="The server's OpenAI API root, e.g. https://api.example.com/v1",
        json_schema_extra={"label": "Base URL", "type": "text", "showWhen": {"backend": ["openai_compatible"]}},
    )
    api_key: str = Field(
        default="",
        max_length=140,
        description="A project secret allowed for the data_pipeline stage, written secret://NAME",
        json_schema_extra={"label": "API key (secret://NAME)", "type": "text"},
    )
    task: Literal["classification", "instruction"] = Field(
        default="classification",
        json_schema_extra={
            "label": "Rows to write",
            "type": "select",
            "options": [
                {"value": "classification", "label": "Text with a label"},
                {"value": "instruction", "label": "Prompt and response"},
            ],
        },
    )
    description: str = Field(
        default="Messages that customers send to the support desk of a software company.",
        min_length=1,
        max_length=4000,
        json_schema_extra={"label": "What the data is", "type": "text"},
    )
    labels: list[str] = Field(
        default_factory=lambda: [
            "billing: questions or complaints about charges and invoices",
            "bug: reports that the product does not work",
            "feature: requests for something new",
        ],
        max_length=100,
        description="One per label; 'label: meaning' tells the model what the label means",
        json_schema_extra={"label": "Labels", "type": "tags", "showWhen": {"task": ["classification"]}},
    )
    topics: list[str] = Field(
        default_factory=lambda: ["mobile app", "web dashboard", "account and sign-in", "exports and reports"],
        max_length=200,
        json_schema_extra={"label": "Topics", "type": "tags"},
    )
    styles: list[str] = Field(
        default_factory=lambda: ["short and informal", "detailed and polite", "frustrated"],
        max_length=50,
        json_schema_extra={"label": "Styles", "type": "tags"},
    )
    examples: list[FewShot] = Field(
        default_factory=list,
        max_length=50,
        description="A few real examples to imitate (shown to the model, never copied into the data)",
        json_schema_extra={
            "label": "Examples",
            "type": "rows",
            "item_fields": [
                {"key": "text", "label": "Text", "type": "text"},
                {"key": "label", "label": "Label", "type": "text"},
            ],
        },
    )
    examples_per_request: int = Field(
        default=3, ge=0, le=10, json_schema_extra={"label": "Examples per request", "type": "number", "advanced": True}
    )
    rows_per_request: int = Field(
        default=10, ge=1, le=50, json_schema_extra={"label": "Rows per request", "type": "number", "advanced": True}
    )
    max_tokens: int = Field(
        default=8000,
        ge=256,
        le=32000,
        description="Longest answer (thinking included)",
        json_schema_extra={"label": "Max tokens per request", "type": "number", "advanced": True},
    )
    temperature: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        json_schema_extra={
            "label": "Temperature",
            "type": "number",
            "step": 0.1,
            "advanced": True,
            "showWhen": {"backend": ["openai_compatible"]},
        },
    )
    json_mode: bool = Field(
        default=True,
        description="Ask the server for a JSON object (response_format); turn off for servers that refuse it",
        json_schema_extra={
            "label": "JSON mode",
            "type": "boolean",
            "advanced": True,
            "showWhen": {"backend": ["openai_compatible"]},
        },
    )
    concurrency: int = Field(
        default=2, ge=1, le=8, json_schema_extra={"label": "Parallel requests", "type": "number", "advanced": True}
    )
    requests_per_minute: int = Field(
        default=60, ge=1, le=600, json_schema_extra={"label": "Requests per minute", "type": "number", "advanced": True}
    )
    timeout_seconds: int = Field(
        default=300, ge=10, le=900, json_schema_extra={"label": "Timeout (s)", "type": "number", "advanced": True}
    )
    price_input: float = Field(
        default=4.0,
        ge=0.0,
        le=1000.0,
        description="Per million input tokens; 0 for a server you run yourself",
        json_schema_extra={"label": "Price in ($/M tokens)", "type": "number", "step": 0.01},
    )
    price_output: float = Field(
        default=20.0,
        ge=0.0,
        le=1000.0,
        description="Per million output tokens",
        json_schema_extra={"label": "Price out ($/M tokens)", "type": "number", "step": 0.01},
    )
    max_cost: float = Field(
        default=5.0,
        ge=0.0,
        le=100_000.0,
        description="A run stops before it would spend more and keeps its rows; 0 for no cap",
        json_schema_extra={"label": "Cost cap per run ($)", "type": "number", "step": 0.5},
    )
    text_column: str = Field(
        default="text", min_length=1, json_schema_extra={"label": "Text column", "type": "text", "advanced": True}
    )
    label_column: str = Field(
        default="label", min_length=1, json_schema_extra={"label": "Label column", "type": "text", "advanced": True}
    )
    prompt_column: str = Field(
        default="prompt", min_length=1, json_schema_extra={"label": "Prompt column", "type": "text", "advanced": True}
    )
    response_column: str = Field(
        default="response",
        min_length=1,
        json_schema_extra={"label": "Response column", "type": "text", "advanced": True},
    )

    @model_validator(mode="after")
    def _consistent(self) -> LLMTextSettings:
        if self.api_key and not SECRET_REFERENCE.match(self.api_key):
            raise ValueError("api_key must be a project secret written secret://NAME, never the key itself")
        if self.task == "classification" and len(self.label_names()) < MIN_LABELS:
            raise ValueError("labels: give at least two labels")
        if len(set(self.label_names())) != len(self.label_names()):
            raise ValueError("labels: each label must be given once")
        return self

    def label_names(self) -> list[str]:
        return [_label(entry)[0] for entry in self.labels]

    def columns(self) -> list[str]:
        if self.task == "classification":
            return [self.text_column, self.label_column]
        return [self.prompt_column, self.response_column]


def _label(entry: str) -> tuple[str, str]:
    match = LABEL_MEANING.match(entry)
    return (match.group(1), match.group(2).strip()) if match else (entry.strip(), "")


@dataclass(frozen=True)
class Cell:
    topic: str
    style: str
    label: str
    meaning: str


def _cells(s: LLMTextSettings, rng: np.random.Generator) -> list[Cell]:
    labels = [_label(entry) for entry in s.labels] if s.task == "classification" else [("", "")]
    grid = [
        Cell(topic, style, label, meaning)
        for topic, style, (label, meaning) in itertools.product(s.topics or [""], s.styles or [""], labels)
    ]
    order = rng.permutation(len(grid))
    return [grid[int(i)] for i in order]


def _schema(s: LLMTextSettings) -> dict[str, object]:
    fields = ["text"] if s.task == "classification" else ["prompt", "response"]
    item = {
        "type": "object",
        "properties": {name: {"type": "string"} for name in fields},
        "required": fields,
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"rows": {"type": "array", "items": item}},
        "required": ["rows"],
        "additionalProperties": False,
    }


def _prompt(s: LLMTextSettings, cell: Cell, shots: list[FewShot]) -> str:
    lines = [f"The dataset: {s.description.strip()}", ""]
    if s.task == "classification":
        meaning = f" ({cell.meaning})" if cell.meaning else ""
        lines.append(f"Write {s.rows_per_request} different examples whose label is '{cell.label}'{meaning}.")
    else:
        lines.append(f"Write {s.rows_per_request} different pairs of a user's prompt and an ideal response to it.")
    if cell.topic:
        lines.append(f"Topic: {cell.topic}.")
    if cell.style:
        lines.append(f"Style: {cell.style}.")
    if shots:
        lines += ["", "Examples of real data (imitate their kind, do not copy them):"]
        for shot in shots:
            lines.append(f"- {shot.text}" + (f" [label: {shot.label}]" if shot.label else ""))
    fields = '{"text": "..."}' if s.task == "classification" else '{"prompt": "...", "response": "..."}'
    lines += ["", f'Answer with JSON only: {{"rows": [{fields}, ...]}} with exactly {s.rows_per_request} rows.']
    return "\n".join(lines)


def parse_rows(text: str) -> list[Any] | None:
    """The ``rows`` list of an answer: plain JSON, JSON in a code fence, or a bare list; None when none parses."""
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    try:
        data = json.loads(candidate)
    except ValueError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(candidate[start : end + 1])
        except ValueError:
            return None
    if isinstance(data, dict):
        data = data.get("rows")
    return data if isinstance(data, list) else None


def _record(s: LLMTextSettings, item: Any, cell: Cell) -> GeneratedRecord | None:
    if not isinstance(item, dict):
        return None
    if s.task == "classification":
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        return GeneratedRecord({s.text_column: text.strip(), s.label_column: cell.label})
    prompt, response = item.get("prompt"), item.get("response")
    if not all(isinstance(v, str) and v.strip() for v in (prompt, response)):
        return None
    return GeneratedRecord({s.prompt_column: str(prompt).strip(), s.response_column: str(response).strip()})


def make_client(s: LLMTextSettings, ctx: GenerationContext) -> LLMClient:
    """The real client for the settings: the key from the run's secrets, the base URL checked against the network
    policy (``DATA_GENERATION_LLM_URLS``)."""
    from backend.core.platform.config import settings

    if s.backend == "anthropic" and not s.api_key:
        raise GeneratorError(
            "Claude needs a key: store it as a project secret and write secret://NAME", "settings.api_key"
        )
    if s.backend == "openai_compatible" and not s.base_url.strip():
        raise GeneratorError("Give the server's OpenAI API root, e.g. https://api.example.com/v1", "settings.base_url")
    key = ctx.secret(s.api_key.removeprefix("secret://")) if s.api_key else ""
    if s.backend == "anthropic":
        from backend.core.engines.data_generation.llm.anthropic_api import AnthropicClient

        return AnthropicClient(api_key=key, model=s.model, timeout=float(s.timeout_seconds))
    from backend.core.engines.data_generation.llm.endpoint import check_base_url
    from backend.core.engines.data_generation.llm.openai_compatible import OpenAICompatibleClient

    base_url = check_base_url(s.base_url, settings.DATA_GENERATION_LLM_URLS)
    return OpenAICompatibleClient(
        base_url=base_url,
        model=s.model,
        api_key=key,
        temperature=s.temperature,
        json_mode=s.json_mode,
        timeout=float(s.timeout_seconds),
    )


def estimate(s: LLMTextSettings, rows: int) -> dict[str, Any]:
    """Requests, tokens and the most a run of ``rows`` rows can cost (every answer at ``max_tokens``)."""
    requests = math.ceil(rows / s.rows_per_request)
    prompt_tokens = len(SYSTEM_PROMPT + _prompt(s, Cell("x" * 20, "x" * 20, "x" * 10, ""), [])) // CHARS_PER_TOKEN
    shot_tokens = sum(len(e.text) for e in s.examples[: s.examples_per_request]) // CHARS_PER_TOKEN
    input_tokens = requests * (prompt_tokens + shot_tokens)
    output_tokens = requests * s.max_tokens
    worst = Pricing(s.price_input, s.price_output).cost(input_tokens, output_tokens)
    return {
        "requests": requests,
        "input_tokens": input_tokens,
        "max_output_tokens": output_tokens,
        "max_cost": round(worst, 4),
        "cost_cap": s.max_cost or None,
    }


@dataclass
class _Request:
    index: int
    cell: Cell
    prompt: str
    key: str


def generate_llm(s: LLMTextSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    rng = np.random.default_rng(ctx.seed)
    cells = _cells(s, rng)
    caps = [c for c in (s.max_cost or None, ctx.max_cost) if c]
    budget = Budget(Pricing(s.price_input, s.price_output), min(caps) if caps else None)
    cache = ResponseCache(ctx.cache_dir)
    schema = _schema(s)
    needed = math.ceil(rows / s.rows_per_request)
    max_requests = needed * MAX_ATTEMPT_FACTOR + 1
    interval = 60.0 / s.requests_per_minute
    stats: dict[str, Any] = {
        "backend": s.backend,
        "model": s.model,
        "requests": 0,
        "cached": 0,
        "failed_requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost": 0.0,
        "cost_cap": budget.limit,
        "stopped": None,
    }
    ctx.metrics.update(stats)
    collected = 0
    index = 0
    client = ctx.llm_client(s) if ctx.llm_client is not None else make_client(s, ctx)
    try:
        with ThreadPoolExecutor(max_workers=s.concurrency, thread_name_prefix="llm-gen") as pool:
            while collected < rows and index < max_requests:
                ctx.checkpoint()
                wave: list[_Request] = []
                for _ in range(min(s.concurrency, max_requests - index)):
                    cell = cells[index % len(cells)]
                    count = min(s.examples_per_request, len(s.examples))
                    picks: list[int] = (
                        [int(i) for i in rng.choice(len(s.examples), size=count, replace=False)] if count else []
                    )
                    prompt = _prompt(s, cell, [s.examples[int(i)] for i in picks])
                    key = request_key(
                        {
                            "backend": s.backend,
                            "base_url": s.base_url.strip(),
                            "model": s.model,
                            "system": SYSTEM_PROMPT,
                            "user": prompt,
                            "max_tokens": s.max_tokens,
                            "temperature": s.temperature if s.backend == "openai_compatible" else None,
                            "seed": ctx.seed,
                            "index": index,
                        }
                    )
                    wave.append(_Request(index, cell, prompt, key))
                    index += 1
                started = time.monotonic()
                answers, capped = _send(wave, client, cache, budget, schema, s, pool, ctx)
                for request, answer in zip(wave[: len(answers)], answers, strict=True):
                    if isinstance(answer, LLMError):
                        if collected == 0 and ctx.metrics["requests"] == 0:
                            raise answer  # nothing worked yet: a bad key, model or URL, shown to the user
                        ctx.metrics["failed_requests"] += 1
                        continue
                    items = parse_rows(answer.text) if answer.stop_reason not in ("refusal",) else None
                    if items is None:
                        reason = "model_refused" if answer.stop_reason == "refusal" else "unparseable_answer"
                        ctx.metrics[reason] = ctx.metrics.get(reason, 0) + 1
                        continue
                    for item in items:
                        record = _record(s, item, request.cell)
                        if record is None:
                            ctx.rejected["bad_row"] = ctx.rejected.get("bad_row", 0) + 1
                            continue
                        if collected < rows:
                            collected += 1
                            yield record
                ctx.metrics["cost"] = round(budget.spent, 6)
                if capped:
                    ctx.metrics["stopped"] = "cost_cap"
                    break
                ctx.progress(collected / rows, f"Generated {collected:,} of {rows:,} rows (${budget.spent:,.2f})")
                elapsed = time.monotonic() - started
                if collected < rows and index < max_requests and elapsed < interval * len(wave):
                    time.sleep(interval * len(wave) - elapsed)
            else:
                if collected < rows:
                    ctx.metrics["stopped"] = "attempts"
    finally:
        ctx.metrics["cost"] = round(budget.spent, 6)
        client.close()
    logger.info(
        "LLM generator: %d rows from %d requests (%d cached), $%.4f",
        collected,
        ctx.metrics["requests"],
        ctx.metrics["cached"],
        budget.spent,
    )


def _send(
    wave: list[_Request],
    client: LLMClient,
    cache: ResponseCache,
    budget: Budget,
    schema: dict[str, object],
    s: LLMTextSettings,
    pool: ThreadPoolExecutor,
    ctx: GenerationContext,
) -> tuple[list[Completion | LLMError], bool]:
    """The answers of the wave's first requests, in order: cached ones free, the others sent in parallel. The wave is
    cut at the first request whose worst case would not fit under the cost cap; the flag says it was."""
    cut = len(wave)
    cached: dict[int, Completion] = {}
    held: dict[int, float] = {}
    for position, request in enumerate(wave):
        hit = cache.get(request.key)
        if hit is not None:
            cached[position] = hit
            continue
        hold = budget.reserve(len(SYSTEM_PROMPT + request.prompt) // CHARS_PER_TOKEN, s.max_tokens)
        if hold is None:
            cut = position
            break
        held[position] = hold
    ctx.metrics["cached"] += sum(1 for position in cached if position < cut)
    futures = {
        position: pool.submit(client.complete, SYSTEM_PROMPT, wave[position].prompt, s.max_tokens, schema)
        for position in held
    }
    answers: dict[int, Completion | LLMError] = {p: c for p, c in cached.items() if p < cut}
    for position, future in futures.items():
        try:
            completion = future.result()
        except LLMError as exc:
            budget.settle(held[position], None)
            answers[position] = exc
            continue
        budget.settle(held[position], completion)
        ctx.metrics["requests"] += 1
        ctx.metrics["input_tokens"] += completion.input_tokens
        ctx.metrics["output_tokens"] += completion.output_tokens
        if completion.stop_reason not in ("refusal", "schema_enforcement_failed", "max_tokens", "length"):
            cache.put(wave[position].key, completion)
        answers[position] = completion
    return [answers[position] for position in range(cut)], cut < len(wave)


KIND = GeneratorKind(
    id="text.llm",
    name="Written by a language model",
    modality="text",
    description=(
        "Examples written by Claude or an OpenAI-compatible model from a grid of topics, styles and labels, "
        "with a few of your own examples to imitate. Capped by cost; answers are cached."
    ),
    settings=LLMTextSettings,
    output="table",
    label_field="label_column",
    generate=generate_llm,
    warning=TERMS_WARNING,
    calls_model=True,
    estimate=estimate,
)

KINDS = [KIND]
