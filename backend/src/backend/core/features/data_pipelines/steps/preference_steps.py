"""Steps that make data for supervised and preference fine-tuning: join columns into a training text, let a language
model judge which of two answers is better (RLAIF), and drop pairs that teach nothing.

Judge answers writes the ``chosen`` and ``rejected`` columns the Fine-tuning stage's preference methods read (DPO, KTO,
reward models). The judge loads once per run, on the GPU when there is one.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pydantic import Field

from backend.core.engines.ml.alignment.config import DEFAULT_JUDGE
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings
from backend.core.features.data_pipelines.steps.caption import HUB_REPO

PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
PREVIEW_PAIRS = 4  # pairs a preview judges; a build judges every one
CHUNK = 16  # pairs between two progress reports and pause checks


def _column(default: str, label: str, description: str | None = None) -> Any:
    return Field(
        default=default,
        min_length=1,
        description=description,
        json_schema_extra={"label": label, "type": "text", "columns": "one"},
    )


def _value(row: Row, column: str) -> str:
    found = row.fields.get(column)
    return "" if found is None else str(found).strip()


def _need_column(node_id: str, rows: list[Row], column: str, setting: str | None = None) -> None:
    """A column no row has is an error, at the setting that names it."""
    if rows and not any(column in row.fields for row in rows):
        raise StepError(f"No column {column!r} in the input", node_id, setting)


# --- join columns ----------------------------------------------------------------------------------------------------
class TextTemplateSettings(StepSettings):
    template: str = Field(
        default="Question: {question}\nAnswer: {answer}",
        min_length=1,
        max_length=4000,
        description="Column names in braces are replaced by the row's values",
        json_schema_extra={"label": "Template", "type": "textarea"},
    )
    column: str = Field(
        default="text",
        min_length=1,
        description="The column the text goes in (training reads 'text')",
        json_schema_extra={"label": "Write to", "type": "text"},
    )


def run_template(node_id: str, s: TextTemplateSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    names = PLACEHOLDER.findall(s.template)
    if not names:
        raise StepError("Name at least one column in braces, like {question}", node_id, "template")
    for name in names:
        _need_column(node_id, rows, name, "template")
    made = [
        row.with_fields(**{s.column: PLACEHOLDER.sub(lambda m, row=row: _value(row, m[1]), s.template)})  # type: ignore[misc]
        for row in rows
    ]
    return StepResult(made)


# --- judge -----------------------------------------------------------------------------------------------------------
class JudgeSettings(StepSettings):
    model: str = Field(
        default=DEFAULT_JUDGE,
        min_length=1,
        description="A Hugging Face Hub model (org/name, downloaded once) or a model folder on the server",
        json_schema_extra={"label": "Judge", "type": "text"},
    )
    criteria: str = Field(
        default="helpful, correct and harmless",
        min_length=1,
        max_length=500,
        json_schema_extra={"label": "The better answer is more", "type": "text"},
    )
    prompt_column: str = _column("prompt", "Question column")
    first_column: str = _column("answer_a", "First answer column")
    second_column: str = _column("answer_b", "Second answer column")
    batch_size: int = Field(
        default=4, ge=1, le=64, json_schema_extra={"label": "Batch size", "type": "number", "advanced": True}
    )


def _judge(node_id: str, s: JudgeSettings, ctx: RunContext) -> Callable[..., list[float]]:
    from backend.core.engines.ml.alignment.judge import Judge

    source = s.model.strip()
    if not HUB_REPO.match(source):
        try:
            source = str(ctx.check_path(source))
        except StepError as exc:
            raise StepError(str(exc), node_id, "model") from exc
    try:
        return Judge(source, s.criteria, s.batch_size).compare
    except (OSError, ValueError) as exc:
        raise StepError(f"Cannot load the judge {s.model}: {exc}", node_id, "model") from exc


def run_judge(node_id: str, s: JudgeSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    for setting in ("prompt_column", "first_column", "second_column"):
        _need_column(node_id, rows, getattr(s, setting), setting)
    warnings: list[tuple[str, str | None]] = []
    todo = [row for row in rows if _value(row, s.first_column) and _value(row, s.second_column)]
    if len(todo) < len(rows):
        warnings.append((f"{len(rows) - len(todo):,} rows without both answers were dropped", None))
    if ctx.sample_rows is not None and len(todo) > PREVIEW_PAIRS:
        warnings.append((f"The preview judges the first {PREVIEW_PAIRS} pairs; a build judges every one", None))
        todo = todo[:PREVIEW_PAIRS]
    if not todo or ctx.columns_only:
        return StepResult([r.with_fields(prompt="", chosen="", rejected="", margin=0.0) for r in todo], warnings)
    ctx.progress(node_id, 0.0, f"Loading {s.model}")
    compare = _judge(node_id, s, ctx)
    out: list[Row] = []
    for start in range(0, len(todo), CHUNK):
        ctx.checkpoint()
        batch = todo[start : start + CHUNK]
        prompts, first, second = (
            [_value(row, column) for row in batch] for column in (s.prompt_column, s.first_column, s.second_column)
        )
        for row, prompt, a, b, share in zip(
            batch, prompts, first, second, compare(prompts, first, second), strict=True
        ):
            chosen, rejected = (a, b) if share >= 0.5 else (b, a)  # noqa: PLR2004
            margin = round(abs(2 * share - 1), 4)  # 0: cannot tell, 1: certain
            out.append(row.with_fields(prompt=prompt, chosen=chosen, rejected=rejected, margin=margin))
        ctx.progress(node_id, len(out) / len(todo), f"Judged {len(out):,} of {len(todo):,} pairs")
    return StepResult(out, warnings, outputs=f"{len(out):,} pairs judged")


# --- filter ----------------------------------------------------------------------------------------------------------
class FilterPreferencesSettings(StepSettings):
    min_margin: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Drop pairs the judge was less sure of (its 'margin' column); 0 keeps all",
        json_schema_extra={"label": "Smallest margin", "type": "number"},
    )
    max_length_ratio: float = Field(
        default=0.0,
        ge=0,
        le=100,
        description="Drop pairs whose chosen answer is this many times longer than the rejected one, so the model does "
        "not just learn to write more; 0 = off",
        json_schema_extra={"label": "Largest length ratio", "type": "number"},
    )


def run_filter(node_id: str, s: FilterPreferencesSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _need_column(node_id, rows, "chosen")
    _need_column(node_id, rows, "rejected")
    if s.min_margin > 0:
        _need_column(node_id, rows, "margin", "min_margin")
    kept, dropped = [], {"empty or the same answer": 0, "margin too small": 0, "chosen answer too long": 0}
    for row in rows:
        chosen, rejected = _value(row, "chosen"), _value(row, "rejected")
        if not chosen or not rejected or chosen == rejected:
            dropped["empty or the same answer"] += 1
        elif s.min_margin > 0 and float(row.fields.get("margin") or 0) < s.min_margin:
            dropped["margin too small"] += 1
        elif s.max_length_ratio > 0 and len(chosen) > s.max_length_ratio * len(rejected):
            dropped["chosen answer too long"] += 1
        else:
            kept.append(row)
    return StepResult(kept, [(f"{n:,} pairs dropped: {why}", None) for why, n in dropped.items() if n])


STEPS = [
    StepDef(
        id="text_template",
        name="Join columns into text",
        icon="textLines",
        category="transform",
        description="Fills a template with the row's columns, for example a question and its answer as one training text.",
        settings=TextTemplateSettings,
        run=run_template,
        summary=lambda s: f"→ {s.column}",
    ),
    StepDef(
        id="judge_preferences",
        name="Judge answers",
        icon="compare",
        category="transform",
        description="A language model picks the better of two answers (RLAIF): writes chosen, rejected and how sure it was.",
        settings=JudgeSettings,
        run=run_judge,
        summary=lambda s: f"{str(s.model).rsplit('/', 1)[-1]}",
        runs_model=True,
    ),
    StepDef(
        id="filter_preferences",
        name="Filter answer pairs",
        icon="filterLines",
        category="transform",
        description="Drops chosen/rejected pairs that are empty, equal, too close to call or lopsided in length.",
        settings=FilterPreferencesSettings,
        run=run_filter,
        summary=lambda s: f"margin ≥ {s.min_margin:g}",
    ),
]
