"""Join columns into one text, for example a question and its answer as a training example."""

from __future__ import annotations

import re

from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings

PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


def cell_text(row: Row, column: str) -> str:
    found = row.fields.get(column)
    return "" if found is None else str(found).strip()


def need_column(node_id: str, rows: list[Row], column: str, setting: str | None = None) -> None:
    """A column no row has is an error, at the setting that names it."""
    if rows and not any(column in row.fields for row in rows):
        raise StepError(f"No column {column!r} in the input", node_id, setting)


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
        need_column(node_id, rows, name, "template")
    made = [
        row.with_fields(**{s.column: PLACEHOLDER.sub(lambda m, row=row: cell_text(row, m[1]), s.template)})  # type: ignore[misc]
        for row in rows
    ]
    return StepResult(made)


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
]
