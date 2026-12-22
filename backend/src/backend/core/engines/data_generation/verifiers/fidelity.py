"""The fidelity verifier (D25 §8.12): compares the kept rows with a real dataset of the project (per-column
distances, correlation drift, distance to the closest real row) and can drop rows that copy a real row."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import Field

from backend.core.engines.data_generation.fidelity import compare
from backend.core.engines.data_generation.keys import row_key
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError
from backend.core.engines.data_generation.verifiers.base import Verifier, VerifierSettings, VerifyResult

TABLES = frozenset({"tabular", "timeseries"})
DEFAULT_REFERENCE_ROWS = 50_000
MAX_REFERENCE_ROWS = 200_000


class FidelitySettings(VerifierSettings):
    dataset_id: str = Field(
        default="",
        description="A real dataset of this project to compare with",
        json_schema_extra={"label": "Real dataset", "type": "select", "optionsFrom": "datasets"},
    )
    columns: list[str] = Field(
        default_factory=list,
        description="Columns to compare; empty for every column both have",
        json_schema_extra={"label": "Compare columns", "type": "tags"},
    )
    drop_copies: bool = Field(
        default=True,
        description="Drop generated rows equal to a real row on the compared columns",
        json_schema_extra={"label": "Drop copies of real rows", "type": "boolean"},
    )
    max_reference_rows: int = Field(
        default=DEFAULT_REFERENCE_ROWS,
        ge=100,
        le=MAX_REFERENCE_ROWS,
        description="Real rows used (a seeded sample when the dataset has more)",
        json_schema_extra={"label": "Real rows to compare", "type": "number", "advanced": True},
    )


def check_fidelity(records: list[GeneratedRecord], s: FidelitySettings, ctx: GenerationContext) -> VerifyResult:
    if not s.dataset_id:
        raise GeneratorError("Choose the real dataset to compare with", "dataset_id")
    reference = ctx.reference_rows.get(s.dataset_id)
    if reference is None:
        raise GeneratorError(f"The rows of dataset {s.dataset_id!r} were not loaded for this run", "dataset_id")
    if len(reference) > s.max_reference_rows:
        picks = np.random.default_rng(ctx.seed).choice(len(reference), size=s.max_reference_rows, replace=False)
        reference = [reference[int(i)] for i in sorted(picks)]
    real_columns = list(dict.fromkeys(name for row in reference[:1000] for name in row))
    generated_columns = list(dict.fromkeys(name for r in records[:1000] for name in r.fields))
    columns = s.columns or [c for c in generated_columns if c in set(real_columns)]
    missing = [c for c in columns if c not in real_columns or c not in generated_columns]
    if missing:
        raise GeneratorError(f"Columns not in both datasets: {', '.join(missing)}", "columns")
    if not columns:
        raise GeneratorError(
            "The real dataset has none of the generated columns; name the columns to compare", "columns"
        )
    real_keys = {row_key({c: row.get(c) for c in columns}) for row in reference}
    kept: list[GeneratedRecord] = []
    copies = 0
    for index, record in enumerate(records):
        if index % 5000 == 0:
            ctx.checkpoint()
        if row_key({c: record.fields.get(c) for c in columns}) in real_keys:
            copies += 1
            if s.drop_copies:
                continue
        kept.append(record)
    metrics = {"dataset_id": s.dataset_id, "copies": copies}
    if kept:
        real = pd.DataFrame(reference, columns=real_columns)
        synthetic = pd.DataFrame([r.fields for r in kept], columns=generated_columns)
        metrics |= compare(real, synthetic, columns, ctx.seed, ctx.checkpoint)
    dropped = {"copy_of_real": copies} if copies and s.drop_copies else {}
    return VerifyResult(kept, dropped, metrics)


FIDELITY_VERIFIERS = [
    Verifier(
        id="fidelity",
        name="Fidelity to real data",
        description="Compares the rows with a real dataset (column distributions, correlations, distance to the "
        "closest real row) and drops copies of real rows.",
        modalities=TABLES,
        settings=FidelitySettings,
        check=check_fidelity,
        reference="rows",
    ),
]
