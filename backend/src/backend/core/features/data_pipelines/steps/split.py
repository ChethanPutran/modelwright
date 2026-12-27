"""The split step: train / validation / test, stratified by a label column, reproducible by its seed."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError, seeded
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt

SPLITS = ("train", "validation", "test")
FRACTION_TOLERANCE = 1e-6


class SplitSettings(StepSettings):
    train: float = Field(default=0.8, ge=0, le=1, json_schema_extra={"label": "Train", "type": "number", "step": 0.05})
    validation: float = Field(
        default=0.1, ge=0, le=1, json_schema_extra={"label": "Validation", "type": "number", "step": 0.05}
    )
    test: float = Field(default=0.1, ge=0, le=1, json_schema_extra={"label": "Test", "type": "number", "step": 0.05})
    stratified: bool = Field(default=True, json_schema_extra={"label": "Stratified", "type": "boolean"})
    label_column: str = Field(default="label", json_schema_extra={"label": "Stratify by", "type": "text"})
    seed: int = Field(default=0, ge=0, le=2**31 - 1, json_schema_extra={"label": "Seed", "type": "number"})
    synthetic_rows: Literal["train", "any"] = Field(
        default="train",
        description="Generated or synthetic copies go to train, so validation and test hold only real rows",
        json_schema_extra={
            "label": "Synthetic rows",
            "type": "select",
            "options": [opt("train", "Train only"), opt("any", "Any split")],
        },
    )


def _counts(n: int, fractions: tuple[float, float, float]) -> list[int]:
    """Rows per split for a group of ``n``, rounding so they add up to ``n``."""
    train = math.floor(n * fractions[0] + 0.5)
    validation = min(n - train, math.floor(n * fractions[1] + 0.5))
    return [train, validation, n - train - validation]


def run_split(node_id: str, s: SplitSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    fractions = (s.train, s.validation, s.test)
    if abs(sum(fractions) - 1) > FRACTION_TOLERANCE:
        raise StepError(
            f"Train, validation and test must add up to 1 (they add up to {sum(fractions):g})", node_id, "train"
        )
    warnings: list[tuple[str, str | None]] = []
    stratify = s.stratified and any(s.label_column in row.fields for row in rows)
    if s.stratified and not stratify and rows:
        warnings.append((f"No column {s.label_column!r} to stratify by; split at random", "label_column"))
    assigned: dict[int, str] = {}
    synthetic = {i for i, row in enumerate(rows) if row.variant == "synthetic"}
    if s.synthetic_rows == "train" and synthetic and len(synthetic) < len(rows):
        # Only real rows are split; synthetic ones train. With nothing but synthetic rows the split is the usual one.
        assigned.update(dict.fromkeys(synthetic, "train"))
        if s.validation or s.test:
            warnings.append(
                (f"{len(synthetic):,} synthetic rows go to train; the fractions apply to the real rows", "synthetic_rows")
            )
    groups: dict[Any, list[int]] = {}
    for index, row in enumerate(rows):
        if index in assigned:
            continue
        groups.setdefault(str(row.fields.get(s.label_column)) if stratify else "", []).append(index)
    for group, indexes in sorted(groups.items()):
        ctx.checkpoint()
        order = sorted(indexes, key=lambda i: rows[i].id)
        seeded("split", s.seed, group).shuffle(order)
        start = 0
        for name, count in zip(SPLITS, _counts(len(order), fractions), strict=True):
            for i in order[start : start + count]:
                assigned[i] = name
            start += count
    out = [row.with_fields(split=assigned[i]) for i, row in enumerate(rows)]
    used = sum(1 for name in SPLITS if name in assigned.values())
    return StepResult(out, warnings=warnings, outputs=f"{used} splits")


STEPS = [
    StepDef(
        id="split",
        name="Split",
        category="split",
        icon="split",
        description="Train, validation and test splits, stratified by label; adds a 'split' column.",
        settings=SplitSettings,
        run=run_split,
        summary=lambda s: (
            f"{round(s.train * 100)} / {round(s.validation * 100)} / {round(s.test * 100)}"
            + (" · stratified" if s.stratified else "")
        ),
    ),
]
