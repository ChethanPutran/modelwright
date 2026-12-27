"""Text steps: clean texts, filter them by length and language, remove near duplicates, split them into chunks.

They act on one text column of each row (``text`` by default) and reuse the text preprocessing engine
(``engines.ml.modalities.text.preprocess``), so a data pipeline cleans texts as the Preprocess stage does. A row
without the column (an image row, after Combine rows) passes through unchanged. They are for text rows
(``modalities``). The Spark plugin has its own versions of the first three (``modelwright_spark.text``); on Polars,
and Split into chunks on Spark, they run on the built-in engine.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

from pydantic import Field

from backend.core.engines.ml.modalities.text.preprocess import (
    NearDuplicateFilter,
    PreprocessOptions,
    chunk_words,
    clean_text,
    looks_like_language,
)
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt

TEXT = ("text",)


class TextColumnSettings(StepSettings):
    column: str = Field(default="text", json_schema_extra={"label": "Text column", "type": "text", "columns": "one"})


def _text_rows(node_id: str, column: str, rows: list[Row]) -> None:
    if not column.strip():
        raise StepError("Enter the text column", node_id, "column")
    if rows and not any(column in row.fields for row in rows):
        raise StepError(f"No column {column!r} in the input", node_id, "column")


def _text(row: Row, column: str) -> str:
    value = row.fields.get(column)
    return "" if value is None else str(value)


# --- clean ------------------------------------------------------------------------------------------------------------
class CleanTextSettings(TextColumnSettings):
    method: Literal["standard", "advanced"] = Field(
        default="standard",
        description="Advanced also drops boilerplate lines (cookie banners, 'see also', short lines without a full stop)",
        json_schema_extra={
            "label": "Cleaning",
            "type": "select",
            "options": [opt("standard", "Standard"), opt("advanced", "Advanced")],
        },
    )
    remove_urls: bool = Field(default=True, json_schema_extra={"label": "Remove URLs and emails", "type": "boolean"})
    lowercase: bool = Field(default=False, json_schema_extra={"label": "Lowercase", "type": "boolean"})


def run_clean_text(node_id: str, s: CleanTextSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _text_rows(node_id, s.column, rows)
    opts = PreprocessOptions(clean_method=s.method, remove_urls=s.remove_urls, lowercase=s.lowercase)
    out = []
    for row in rows:
        ctx.checkpoint()
        out.append(
            row.with_fields(**{s.column: clean_text(_text(row, s.column), opts)}) if s.column in row.fields else row
        )
    return StepResult(out)


# --- filter -----------------------------------------------------------------------------------------------------------
class FilterTextSettings(TextColumnSettings):
    min_chars: int = Field(default=50, ge=0, json_schema_extra={"label": "Shortest text, characters", "type": "number"})
    max_chars: int = Field(
        default=100_000, ge=1, json_schema_extra={"label": "Longest text, characters", "type": "number"}
    )
    language: Literal["any", "en"] = Field(
        default="any",
        description="English keeps texts whose letters are mostly Latin (a quick check, not a language detector)",
        json_schema_extra={"label": "Language", "type": "select", "options": [opt("any", "Any"), opt("en", "English")]},
    )


def check_lengths(node_id: str, s: FilterTextSettings) -> None:
    if s.max_chars < s.min_chars:
        raise StepError("The longest text must not be shorter than the shortest", node_id, "max_chars")


def run_filter_text(node_id: str, s: FilterTextSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _text_rows(node_id, s.column, rows)
    check_lengths(node_id, s)
    out = []
    for row in rows:
        ctx.checkpoint()
        if s.column not in row.fields:
            out.append(row)
            continue
        text = _text(row, s.column)
        if s.min_chars <= len(text) <= s.max_chars and (s.language == "any" or looks_like_language(text, s.language)):
            out.append(row)
    return StepResult(out, outputs=f"{len(rows) - len(out):,} texts dropped")


# --- near duplicates --------------------------------------------------------------------------------------------------
class NearDuplicateSettings(TextColumnSettings):
    threshold: float = Field(
        default=0.9,
        ge=0.5,
        le=1.0,
        description="Texts sharing at least this share of their 5-word phrases are duplicates; the first is kept",
        json_schema_extra={"label": "Similarity", "type": "number", "step": 0.05},
    )


def run_near_duplicates(node_id: str, s: NearDuplicateSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _text_rows(node_id, s.column, rows)
    seen = NearDuplicateFilter(s.threshold)
    out = []
    for row in rows:
        ctx.checkpoint()
        if s.column not in row.fields or not seen.is_duplicate(_text(row, s.column)):
            out.append(row)
    return StepResult(out, outputs=f"{len(rows) - len(out):,} near duplicates removed")


# --- chunk ------------------------------------------------------------------------------------------------------------
class ChunkTextSettings(TextColumnSettings):
    size_words: int = Field(
        default=200, ge=10, le=5000, json_schema_extra={"label": "Words per chunk", "type": "number"}
    )
    overlap_words: int = Field(
        default=20, ge=0, json_schema_extra={"label": "Words shared by neighbouring chunks", "type": "number"}
    )


def run_chunk_text(node_id: str, s: ChunkTextSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _text_rows(node_id, s.column, rows)
    if s.overlap_words >= s.size_words:
        raise StepError("The overlap must be smaller than the chunk", node_id, "overlap_words")
    out = []
    for row in rows:
        ctx.checkpoint()
        if s.column not in row.fields:
            out.append(row)
            continue
        pieces = chunk_words(_text(row, s.column), s.size_words, s.overlap_words)
        for index, piece in enumerate(pieces):
            fields: dict[str, Any] = {**row.fields, s.column: piece, "chunk": index}
            out.append(replace(row, id=row.id if len(pieces) == 1 else f"{row.id}~c{index}", fields=fields))
    return StepResult(out, outputs=f"{len(out):,} rows")


STEPS = [
    StepDef(
        id="clean_text",
        name="Clean text",
        category="transform",
        icon="textLines",
        description="Normalises unicode and whitespace, removes control characters and citation marks, and optionally "
        "URLs, boilerplate lines and case.",
        settings=CleanTextSettings,
        run=run_clean_text,
        summary=lambda s: f"{s.column} · {s.method}",
        modalities=TEXT,
    ),
    StepDef(
        id="filter_text",
        name="Filter texts",
        category="transform",
        icon="filterLines",
        description="Keeps the texts within a length range, and optionally the ones that look English.",
        settings=FilterTextSettings,
        run=run_filter_text,
        summary=lambda s: (
            f"{s.min_chars:,}–{s.max_chars:,} chars" + ("" if s.language == "any" else f" · {s.language}")
        ),
        modalities=TEXT,
    ),
    StepDef(
        id="remove_near_duplicates",
        name="Remove near duplicates",
        category="transform",
        icon="copies",
        description="Drops texts that repeat an earlier one almost word for word (MinHash over 5-word phrases).",
        settings=NearDuplicateSettings,
        run=run_near_duplicates,
        summary=lambda s: f"similarity ≥ {s.threshold:g}",
        modalities=TEXT,
    ),
    StepDef(
        id="chunk_text",
        name="Chunk text",
        category="transform",
        icon="tokens",
        description="Splits long texts into overlapping windows of words, one row per chunk (with a 'chunk' number).",
        settings=ChunkTextSettings,
        run=run_chunk_text,
        summary=lambda s: f"{s.size_words} words, {s.overlap_words} shared",
        modalities=TEXT,
    ),
]
