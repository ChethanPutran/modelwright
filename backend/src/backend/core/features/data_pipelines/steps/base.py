"""What a data step is: its catalog entry, its settings model (defaults and limits) and the function that runs it.

A step's form fields for ``GET /data-pipelines/steps`` are read from its settings model: each field carries its label
and control type in ``json_schema_extra`` and its limits as ``ge``/``le``, so the defaults live in one place.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from annotated_types import Ge, Le
from pydantic import BaseModel, ConfigDict, ValidationError

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError

Category = Literal["source", "transform", "split", "output"]
COMING_SOON = "Coming soon"


class StepSettings(BaseModel):
    """Base of every step's settings: unknown keys are refused so a typo does not pass silently."""

    model_config = ConfigDict(extra="forbid")


@dataclass
class StepResult:
    rows: list[Row]
    warnings: list[tuple[str, str | None]] = field(default_factory=list)  # (message, settings field)
    outputs: str | None = None  # display text for non-row outputs ("3 splits")


StepRun = Callable[[str, Any, list[Row], RunContext], StepResult]
# The same step on a pandas DataFrame (document framework "pandas"): (node id, settings, frame, context) -> frame.
StepRunPandas = Callable[[str, Any, Any, RunContext], Any]


@dataclass(frozen=True)
class StepDef:
    id: str
    name: str
    category: Category
    description: str
    settings: type[StepSettings]
    run_pandas: StepRunPandas | None = None  # the pandas version of a table step; None: the row engine runs it
    run: StepRun | None = None  # None: listed in the catalog as coming soon, refused in a graph
    disabled_note: str | None = None
    summary: Callable[[Any], str] | None = None  # one line under the title on the graph

    @property
    def disabled(self) -> bool:
        return self.run is None

    def parse(self, node_id: str, settings: dict[str, Any] | None) -> Any:
        """The node's settings as this step's model; a bad value is a StepError naming the field."""
        try:
            return self.settings.model_validate(settings or {})
        except ValidationError as exc:
            first = exc.errors()[0]
            key = str(first["loc"][0]) if first.get("loc") else None
            raise StepError(f"{self.name}: {key or 'settings'}: {first['msg']}", node_id, key) from exc


def _field_spec(key: str, info: Any) -> dict[str, Any]:
    extra: dict[str, Any] = dict(info.json_schema_extra) if isinstance(info.json_schema_extra, dict) else {}
    spec: dict[str, Any] = {"key": key, "label": extra.pop("label", key), "type": extra.pop("type", "text")}
    if info.default is not None and not info.is_required():
        spec["default"] = info.default
    for item in info.metadata:
        if isinstance(item, Ge):
            spec["min"] = item.ge
        elif isinstance(item, Le):
            spec["max"] = item.le
    if info.description:
        spec["helperText"] = info.description
    spec.update(extra)
    return spec


def catalog_entry(step: StepDef) -> dict[str, Any]:
    """The ``DataStepSpec`` of a step."""
    entry: dict[str, Any] = {
        "id": step.id,
        "name": step.name,
        "category": step.category,
        "description": step.description if not step.disabled else f"{step.description} ({step.disabled_note})",
        "fields": [_field_spec(key, info) for key, info in step.settings.model_fields.items()],
        "disabled": step.disabled,
        "frameworks": ["python", "pandas"] if step.run_pandas is not None else ["python"],
    }
    return entry


def opt(value: str, label: str, disabled_note: str | None = None) -> dict[str, Any]:
    """A select option; a disabled one carries its note (the stage catalog's convention)."""
    option: dict[str, Any] = {"value": value, "label": label}
    if disabled_note:
        option.update({"disabled": True, "note": disabled_note})
    return option


def split_names(text: str) -> list[str]:
    """'a, b,c' -> ['a', 'b', 'c']."""
    return [part.strip() for part in text.split(",") if part.strip()]
