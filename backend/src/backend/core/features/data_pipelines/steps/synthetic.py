"""Synthetic data step: new rows made from existing ones, deterministic for a seed.

Three methods, none needing a model or the network:

- **table_noise**: a copy of each row whose numeric columns get Gaussian noise of ``noise`` x the column's standard
  deviation (integer columns stay integers; columns with a few distinct values are treated as categories and a copy
  keeps them, or with ``swap_rate`` takes another row's value);
- **text_edit**: a copy of each row whose ``column`` text has words dropped (``word_dropout``) and neighbouring words
  swapped (``word_swap``), always keeping at least one word;
- **image_augment**: a randomly flipped, rotated and jittered copy of each image (the Augment step's operations).

Copies are written as rows ``<id>~syn<k>`` with ``variant = "synthetic"`` and, when ``mark_column`` is set, that
column is 1 for them and 0 for the originals. By default only training rows are multiplied (``apply_to``), so a
held-out split never holds a synthetic twin of a training row.
"""

from __future__ import annotations

import statistics
from typing import Any, Literal

from pydantic import Field

from backend.core.engines.ml.modalities.image.transforms import random_augment_op
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError, seeded
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt
from backend.core.features.data_pipelines.steps.base import as_number as _as_number

CATEGORY_MAX_VALUES = 10
MAX_ROWS_OUT = 1_000_000


class SyntheticSettings(StepSettings):
    method: Literal["table_noise", "text_edit", "image_augment"] = Field(
        default="table_noise",
        json_schema_extra={
            "label": "Method",
            "type": "select",
            "options": [
                opt("table_noise", "Table: noisy copies"),
                opt("text_edit", "Text: word dropout and swaps"),
                opt("image_augment", "Image: flip, rotate, jitter"),
            ],
        },
    )
    copies: int = Field(default=1, ge=1, le=20, json_schema_extra={"label": "Copies per row", "type": "number"})
    apply_to: Literal["train", "all"] = Field(
        default="train",
        json_schema_extra={
            "label": "Apply to",
            "type": "select",
            "options": [opt("train", "Train only"), opt("all", "All rows")],
        },
    )
    seed: int = Field(default=0, ge=0, json_schema_extra={"label": "Seed", "type": "number"})
    mark_column: str = Field(
        default="synthetic",
        description="Column set to 1 on synthetic rows and 0 on the others; empty = no column",
        json_schema_extra={"label": "Marker column", "type": "text"},
    )
    noise: float = Field(
        default=0.1, ge=0, le=2, json_schema_extra={"label": "Noise (x std)", "type": "number", "step": 0.05}
    )
    swap_rate: float = Field(
        default=0.0, ge=0, le=1, json_schema_extra={"label": "Category swap rate", "type": "probability"}
    )
    column: str = Field(default="", json_schema_extra={"label": "Text column", "type": "text", "columns": "one"})
    word_dropout: float = Field(
        default=0.1, ge=0, le=0.9, json_schema_extra={"label": "Word dropout", "type": "probability"}
    )
    word_swap: float = Field(default=0.1, ge=0, le=0.9, json_schema_extra={"label": "Word swap", "type": "probability"})


def _numeric_columns(rows: list[Row]) -> dict[str, tuple[float, bool]]:
    """column -> (standard deviation, all integers) of the columns whose every non-empty value is a number and that
    have more than ``CATEGORY_MAX_VALUES`` distinct values."""
    out: dict[str, tuple[float, bool]] = {}
    for name in {key for row in rows for key in row.fields}:
        cells = [row.fields.get(name) for row in rows if row.fields.get(name) not in (None, "")]
        numbers = [_as_number(c) for c in cells]
        if not cells or any(n is None for n in numbers) or len({str(c) for c in cells}) <= CATEGORY_MAX_VALUES:
            continue
        values = [float(n) for n in numbers if n is not None]
        out[name] = (statistics.pstdev(values), all(float(v).is_integer() for v in values))
    return out


def _noisy(
    row: Row, numeric: dict[str, tuple[float, bool]], pools: dict[str, list[Any]], s: SyntheticSettings, rng: Any
) -> dict[str, Any]:
    fields = dict(row.fields)
    for name, (std, integer) in numeric.items():
        value = _as_number(fields.get(name))
        if value is not None:
            moved = value + rng.gauss(0.0, s.noise * std)
            fields[name] = round(moved) if integer else round(moved, 6)
    for name, pool in pools.items():
        if s.swap_rate and rng.random() < s.swap_rate:
            fields[name] = rng.choice(pool)
    return fields


def _edit_text(text: str, s: SyntheticSettings, rng: Any) -> str:
    words = text.split()
    kept = [w for w in words if rng.random() >= s.word_dropout] or words[:1]
    for i in range(len(kept) - 1):
        if rng.random() < s.word_swap:
            kept[i], kept[i + 1] = kept[i + 1], kept[i]
    return " ".join(kept)


def run_synthetic(node_id: str, s: SyntheticSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    if s.method == "text_edit" and not s.column:
        raise StepError("Enter the text column to edit", node_id, "column")
    if len(rows) * (1 + s.copies) > MAX_ROWS_OUT:
        raise StepError(f"That would make over {MAX_ROWS_OUT:,} rows; lower the copies", node_id, "copies")
    warnings: list[tuple[str, str | None]] = []
    if s.method == "text_edit" and rows and not any(s.column in row.fields for row in rows):
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    if s.method == "image_augment" and rows and not any(row.image for row in rows):
        raise StepError("This input has no images; use another method", node_id, "method")
    if s.apply_to == "train" and not any("split" in row.fields for row in rows):
        warnings.append(("No split column: add a Split step first, or apply to all rows", "apply_to"))
    numeric = _numeric_columns(rows) if s.method == "table_noise" else {}
    pools: dict[str, list[Any]] = {}
    if s.method == "table_noise" and s.swap_rate:
        for name in {key for row in rows for key in row.fields} - numeric.keys():
            pool = sorted({row.fields[name] for row in rows if row.fields.get(name) not in (None, "")}, key=str)
            if 1 < len(pool) <= CATEGORY_MAX_VALUES:
                pools[name] = pool
    mark = s.mark_column.strip()
    out: list[Row] = []
    for row in rows:
        ctx.checkpoint()
        out.append(row.with_fields(**{mark: 0}) if mark else row)
        if s.apply_to == "train" and "split" in row.fields and row.fields["split"] != "train":
            continue
        if s.apply_to == "train" and "split" not in row.fields:
            continue
        for k in range(1, s.copies + 1):
            rng = seeded(s.seed, node_id, row.id, k)
            fields, image = dict(row.fields), row.image
            if s.method == "table_noise":
                fields = _noisy(row, numeric, pools, s, rng)
            elif s.method == "text_edit":
                fields[s.column] = _edit_text(str(fields.get(s.column) or ""), s, rng)
            elif image is not None:
                image = image.with_op(random_augment_op(rng, 0.5, 15.0, {}))
            if mark:
                fields[mark] = 1
            out.append(Row(f"{row.id}~syn{k}", fields, image, "synthetic", row.audio))
    made = len(out) - len(rows)
    return StepResult(out, warnings=warnings, outputs=f"{made} synthetic rows")


def _summary(s: SyntheticSettings) -> str:
    return f"{s.method.replace('_', ' ')} · ×{s.copies} · seed {s.seed}"


STEPS = [
    StepDef(
        id="synthesize",
        name="Synthesize rows",
        category="transform",
        icon="generators",
        description="Adds seeded synthetic rows: noisy copies of table rows, edited copies of texts, or "
        "augmented copies of images. Only training rows by default, so no test row has a synthetic twin in train.",
        settings=SyntheticSettings,
        run=run_synthetic,
        summary=_summary,
    )
]
