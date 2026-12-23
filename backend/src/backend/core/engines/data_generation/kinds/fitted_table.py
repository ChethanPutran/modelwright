"""``tabular.fitted``: new rows drawn from a model fitted to one of the project's tables (D25 §8.13).

The generator step loads the table (``reference = "rows"``) before the run; this module fits a Gaussian copula, a
TVAE or a CTGAN on up to ``max_train_rows`` of its rows and samples ``rows`` new ones. A preview fits on fewer rows and epochs so it
stays quick.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Literal

import pandas as pd
from pydantic import Field, JsonValue

from backend.core.engines.data_generation.ctgan import Ctgan, CtganConfig
from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.kinds.tabular import CHECK_EVERY, _cells_ok
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError
from backend.core.engines.data_generation.tabular_synthesis import (
    GaussianCopula,
    TableCodec,
    Tvae,
    TvaeConfig,
    plan_columns,
    require_rows,
)

logger = logging.getLogger(__name__)

PREVIEW_TRAIN_ROWS = 3_000
PREVIEW_EPOCHS = 15
MAX_EPOCHS = 1_000
MAX_TRAIN_ROWS = 200_000
MAX_COLUMNS = 500
NEURAL: list[JsonValue] = ["tvae", "ctgan"]  # the methods that train a network (their settings show only for them)


class FittedTableSettings(KindSettings):
    dataset_id: str = Field(
        default="",
        description="A table of this project to learn from",
        json_schema_extra={"label": "Real dataset", "type": "select", "optionsFrom": "datasets"},
    )
    method: Literal["gaussian_copula", "tvae", "ctgan"] = Field(
        default="gaussian_copula",
        json_schema_extra={
            "label": "Method",
            "type": "select",
            "options": [
                {"value": "gaussian_copula", "label": "Gaussian copula (fast, keeps column shapes and correlations)"},
                {"value": "tvae", "label": "TVAE (neural network, learns non-linear relations; slower)"},
                {"value": "ctgan", "label": "CTGAN (conditional GAN, good with rare categories; slowest)"},
            ],
        },
    )
    columns: list[str] = Field(
        default_factory=list,
        max_length=MAX_COLUMNS,
        description="Columns to learn; empty for all (ids and free text are skipped)",
        json_schema_extra={"label": "Columns", "type": "tags"},
    )
    epochs: int = Field(
        default=100,
        ge=1,
        le=MAX_EPOCHS,
        description="Passes over the table while fitting",
        json_schema_extra={"label": "Epochs", "type": "number", "showWhen": {"method": NEURAL}},
    )
    batch_size: int = Field(
        default=500,
        ge=16,
        le=10_000,
        json_schema_extra={"label": "Batch size", "type": "number", "advanced": True, "showWhen": {"method": NEURAL}},
    )
    hidden_dim: int = Field(
        default=128,
        ge=8,
        le=1024,
        json_schema_extra={
            "label": "Hidden units",
            "type": "number",
            "advanced": True,
            "showWhen": {"method": NEURAL},
        },
    )
    latent_dim: int = Field(
        default=32,
        ge=2,
        le=256,
        description="TVAE: the size of the latent code; CTGAN: the size of the noise",
        json_schema_extra={
            "label": "Latent size",
            "type": "number",
            "advanced": True,
            "showWhen": {"method": NEURAL},
        },
    )
    learning_rate: float = Field(
        default=0.001,
        gt=0,
        le=0.1,
        json_schema_extra={
            "label": "Learning rate",
            "type": "number",
            "step": 0.0005,
            "advanced": True,
            "showWhen": {"method": ["tvae"]},
        },
    )
    max_train_rows: int = Field(
        default=50_000,
        ge=100,
        le=MAX_TRAIN_ROWS,
        description="Rows learned from (a seeded sample when the table has more)",
        json_schema_extra={"label": "Most rows to learn from", "type": "number", "advanced": True},
    )


def _frame(s: FittedTableSettings, ctx: GenerationContext) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    if not s.dataset_id:
        raise GeneratorError("Choose the real dataset to learn from", "settings.dataset_id")
    reference = ctx.reference_rows.get(s.dataset_id)
    if reference is None:
        raise GeneratorError(
            f"The rows of dataset {s.dataset_id!r} were not loaded for this run", "settings.dataset_id"
        )
    frame = pd.DataFrame(reference)
    wanted = s.columns or [str(c) for c in frame.columns]
    missing = [c for c in wanted if c not in frame.columns]
    if missing:
        raise GeneratorError(f"Columns not in the dataset: {', '.join(missing)}", "settings.columns")
    usable, skipped = plan_columns(frame, wanted)
    if not usable:
        raise GeneratorError("None of the columns can be learned (ids and free text are skipped)", "settings.columns")
    limit = PREVIEW_TRAIN_ROWS if ctx.preview else s.max_train_rows
    if len(frame) > limit:
        frame = frame.sample(n=limit, random_state=ctx.seed)
    require_rows(frame)
    return frame.reset_index(drop=True), usable, skipped


def columns_of(s: FittedTableSettings, reference: list[dict[str, Any]]) -> list[str]:
    """The columns a run would produce from the (sampled) rows of the dataset: the chosen ones, minus skipped."""
    if not reference:
        return list(s.columns)
    frame = pd.DataFrame(reference)
    wanted = [c for c in (s.columns or [str(c) for c in frame.columns]) if c in frame.columns]
    return plan_columns(frame, wanted)[0]


def generate_fitted(s: FittedTableSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    frame, columns, skipped = _frame(s, ctx)
    _cells_ok(rows, len(columns))
    codec = TableCodec.fit(frame, columns)
    epochs = min(s.epochs, PREVIEW_EPOCHS) if ctx.preview else s.epochs
    info: dict[str, Any] = {
        "method": s.method,
        "train_rows": len(frame),
        "columns": columns,
        "skipped": skipped,
    }
    if s.method == "tvae":
        config = TvaeConfig(epochs, s.batch_size, s.hidden_dim, s.latent_dim, s.learning_rate)
        model = Tvae.fit(frame, codec, config, ctx.seed, ctx.checkpoint, ctx.progress)
        info |= {"epochs": epochs, "loss": round(model.loss, 4), "device": model.device}
        ctx.progress(1.0, "Drawing rows")
        drawn = model.sample(rows, ctx.seed + 1)
    elif s.method == "ctgan":
        ctgan_config = CtganConfig(epochs, s.batch_size, s.hidden_dim, s.latent_dim)
        ctgan = Ctgan.fit(frame, codec, ctgan_config, ctx.seed, ctx.checkpoint, ctx.progress)
        info |= {
            "epochs": epochs,
            "loss": round(ctgan.loss, 4),
            "discriminator_loss": round(ctgan.discriminator_loss, 4),
            "device": ctgan.device,
        }
        ctx.progress(1.0, "Drawing rows")
        drawn = ctgan.sample(rows, ctx.seed + 1)
    else:
        ctx.progress(0.0, "Fitting the table model")
        copula = GaussianCopula.fit(frame, codec, ctx.seed, ctx.checkpoint)
        drawn = copula.sample(rows, ctx.seed + 1)
    ctx.metrics["fitted"] = info
    for index, row in enumerate(drawn):
        if index % CHECK_EVERY == 0:
            ctx.checkpoint()
        yield GeneratedRecord(row)


KIND = GeneratorKind(
    id="tabular.fitted",
    name="Learned from a real table",
    modality="tabular",
    description=(
        "Fits a model to one of your tables and draws new rows that keep its column distributions and relations. "
        "The rows are new but can resemble real ones: add the Fidelity verifier to check for copies."
    ),
    settings=FittedTableSettings,
    output="table",
    generate=generate_fitted,
    reference="rows",
    fits_model=True,
)

KINDS = [KIND]

__all__ = ["KIND", "KINDS", "FittedTableSettings", "columns_of", "generate_fitted"]
