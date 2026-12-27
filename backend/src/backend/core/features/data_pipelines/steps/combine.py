"""The Combine rows step: every row of every input as one table (real rows and generated ones before a split)."""

from __future__ import annotations

from backend.core.features.data_pipelines.rows import Row, RunContext
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings


class CombineSettings(StepSettings):
    pass


def run_combine(node_id: str, s: CombineSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    synthetic = sum(1 for row in rows if row.variant == "synthetic")
    return StepResult(rows, outputs=f"{len(rows):,} rows" + (f" ({synthetic:,} synthetic)" if synthetic else ""))


STEPS = [
    StepDef(
        id="combine",
        name="Combine rows",
        category="transform",
        icon="merge",
        description="Every row of every input, one after another (for example your rows and generated ones).",
        settings=CombineSettings,
        run=run_combine,
        appends_inputs=True,
    ),
]
