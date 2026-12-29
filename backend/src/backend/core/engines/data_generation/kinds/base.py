"""What a generator kind is: its catalog entry, its settings model (defaults and limits) and the function that runs it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext

Output = Literal["table", "image_folder", "audio_folder"]
COMING_SOON = "Coming soon"


class KindSettings(BaseModel):
    """Base of every kind's settings: unknown keys are refused so a typo does not pass silently."""

    model_config = ConfigDict(extra="forbid")


Generate = Callable[[Any, int, GenerationContext], Iterator[GeneratedRecord]]


@dataclass(frozen=True)
class GeneratorKind:
    id: str  # "tabular.classification"
    name: str
    modality: str  # a key of the modality registry
    description: str
    settings: type[KindSettings]
    output: Output
    label_field: str | None = None  # the settings field naming the label column, if the kind makes labels
    generate: Generate | None = None  # None: listed as coming soon, refused when saved or run
    disabled_note: str | None = None
    warning: str | None = None  # shown beside the kind (e.g. a model provider's terms)
    calls_model: bool = False  # costs money or GPU time per row: previews stay small and wait longer
    estimate: Callable[[Any, int], dict[str, Any]] | None = None  # settings, rows -> requests, tokens, cost
    # What the run loads from the dataset named by the settings' ``dataset_id`` before it starts: "rows" (a table, in
    # GenerationContext.reference_rows); None: nothing.
    reference: str | None = None
    reference_field: str = "dataset_id"  # the settings field that names that dataset
    # Fits a model on one of the project's tables before drawing rows: previews stay small and wait longer, as for kinds
    # that call a model, but there is no cost to cap.
    fits_model: bool = False
    # For such a kind: the columns a run would produce, from its settings and (a sample of) the table's rows.
    columns_of: Callable[[Any, list[dict[str, Any]]], list[str]] | None = None

    @property
    def available(self) -> bool:
        return self.generate is not None
