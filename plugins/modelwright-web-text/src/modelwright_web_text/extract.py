"""Extract text: the main text of each HTML page, without menus, footers and ads (trafilatura)."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import trafilatura
from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt


class ExtractSettings(StepSettings):
    html_column: str = Field(
        default="html", json_schema_extra={"label": "HTML column", "type": "text", "columns": "one"}
    )
    text_column: str = Field(default="text", json_schema_extra={"label": "Text column to write", "type": "text"})
    favor: Literal["balanced", "precision", "recall"] = Field(
        default="balanced",
        description="Precision keeps less but cleaner text; recall keeps more of the page",
        json_schema_extra={
            "label": "Favour",
            "type": "select",
            "options": [opt("balanced", "Balanced"), opt("precision", "Precision"), opt("recall", "Recall")],
        },
    )
    include_tables: bool = Field(default=False, json_schema_extra={"label": "Keep tables", "type": "boolean"})
    keep_html: bool = Field(default=False, json_schema_extra={"label": "Keep the HTML column", "type": "boolean"})


def run_extract(node_id: str, s: ExtractSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    if not s.html_column.strip() or not s.text_column.strip():
        raise StepError("Enter the HTML column and the text column", node_id, "html_column")
    if rows and not any(s.html_column in row.fields for row in rows):
        raise StepError(f"No column {s.html_column!r} in the input", node_id, "html_column")
    out, empty = [], 0
    for row in rows:
        ctx.checkpoint()
        if s.html_column not in row.fields:
            out.append(row)
            continue
        text = trafilatura.extract(
            str(row.fields.get(s.html_column) or ""),
            include_comments=False,
            include_tables=s.include_tables,
            favor_precision=s.favor == "precision",
            favor_recall=s.favor == "recall",
        )
        if not text:
            empty += 1  # a page without main text (a login page, a redirect) is dropped
            continue
        fields = {k: v for k, v in row.fields.items() if s.keep_html or k != s.html_column}
        out.append(replace(row, fields={**fields, s.text_column: text}))
    return StepResult(out, outputs=f"{empty:,} pages without text dropped" if empty else None)


STEP = StepDef(
    id="extract_text",
    name="Extract text",
    category="transform",
    description="The main text of each HTML page, without menus, footers and ads (trafilatura); pages without text "
    "are dropped.",
    settings=ExtractSettings,
    run=run_extract,
    summary=lambda s: f"{s.html_column} → {s.text_column}",
    modalities=("text",),
)
