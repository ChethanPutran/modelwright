"""What a data step is: its catalog entry, its settings model (defaults and limits) and the function that runs it.

A step's form fields for ``GET /data-pipelines/steps`` are read from its settings model: each field carries its label
and control type in ``json_schema_extra`` and its limits as ``ge``/``le``, so the defaults live in one place.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from annotated_types import Ge, Le
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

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
    metrics: dict[str, Any] | None = None  # step-specific figures kept in the node stats (a generator's funnel)


@dataclass
class NativeResult:
    """What a step's plugin-framework version (Polars, Spark) returns: the frame, its warnings and, for a step that renames columns, new name ->
    the column it came from (so a cell the step left alone gets back its original value)."""

    frame: Any
    warnings: list[tuple[str, str | None]] = field(default_factory=list)
    renamed: dict[str, str] = field(default_factory=dict)
    # column -> value to write into the cells the step marked in ``native_bridge.FILLED`` (Fill missing values), so
    # the value keeps its Python type whatever the column's type is.
    filled: dict[str, Any] = field(default_factory=dict)


StepRun = Callable[[str, Any, list[Row], RunContext], StepResult]
# A step that takes its inputs apart (Join): (node id, settings, each input's rows in the order they were connected,
# context) -> result.
StepRunInputs = Callable[[str, Any, list[list[Row]], RunContext], StepResult]
# The same step on a pandas DataFrame (document framework "pandas"): (node id, settings, frame, context) -> frame.
StepRunPandas = Callable[[str, Any, Any, RunContext], Any]
# A step's version for a plugin framework (Polars, Spark) on its frame: the frame carries a position column
# (see ``native_bridge.POS``) the step must keep; it returns a ``NativeResult``.
StepRunNative = Callable[[str, Any, Any, RunContext], "NativeResult"]


@dataclass(frozen=True)
class StepDef:
    id: str
    name: str
    category: Category
    description: str
    settings: type[StepSettings]
    icon: str = ""  # a drawing of the UI's designIcons; empty: its category's (a plugin's step)
    run_pandas: StepRunPandas | None = None  # the pandas version of a table step; None: the row engine runs it
    run: StepRun | None = None  # None: listed in the catalog as coming soon, refused in a graph
    disabled_note: str | None = None
    summary: Callable[[Any], str] | None = None  # one line under the title on the graph
    appends_inputs: bool = False  # several inputs: every row of each (graph.merge), not the rows they share
    # The kinds of rows the step is for (modality ids: "image", "tabular", "text"): a source gives them, any other
    # step takes only them (graph.check_document refuses an input of another kind). Empty: any kind.
    modalities: tuple[str, ...] = ()
    run_inputs: StepRunInputs | None = None  # instead of ``run``: the inputs apart, not merged (graph.merge)
    # Warnings read from a step's settings and input rows, the same on every framework (message, settings field).
    warn: Callable[[Any, list[Row]], list[tuple[str, str | None]]] | None = None
    runs_model: bool = False  # runs a model on its rows (Caption images): a preview gets the longer time limit

    @property
    def disabled(self) -> bool:
        return self.run is None and self.run_inputs is None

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
    default = info.get_default(call_default_factory=True) if not info.is_required() else None
    if default is not None:
        spec["default"] = TypeAdapter(Any).dump_python(default, mode="json")
    for item in info.metadata:
        if isinstance(item, Ge):
            spec["min"] = item.ge
        elif isinstance(item, Le):
            spec["max"] = item.le
    if info.description:
        spec["helperText"] = info.description
    spec.update(extra)
    return spec


def field_specs(model: type[BaseModel]) -> list[dict[str, Any]]:
    """Form fields of a settings model: label and control type from ``json_schema_extra``, limits from ``ge``/``le``."""
    return [_field_spec(key, info) for key, info in model.model_fields.items()]


CATEGORY_ICONS: dict[Category, str] = {
    "source": "sources",
    "transform": "datapipe",
    "split": "split",
    "output": "datasets",
}


def catalog_entry(step: StepDef) -> dict[str, Any]:
    """The ``DataStepSpec`` of a step."""
    entry: dict[str, Any] = {
        "id": step.id,
        "name": step.name,
        "category": step.category,
        "icon": step.icon or CATEGORY_ICONS[step.category],
        "description": step.description if not step.disabled else f"{step.description} ({step.disabled_note})",
        "fields": field_specs(step.settings),
        "disabled": step.disabled,
        "modalities": list(step.modalities),
        "ordered_inputs": step.run_inputs is not None,
    }
    return entry


def opt(value: str, label: str, disabled_note: str | None = None) -> dict[str, Any]:
    """A select option; a disabled one carries its note (the stage catalog's convention)."""
    option: dict[str, Any] = {"value": value, "label": label}
    if disabled_note:
        option.update({"disabled": True, "note": disabled_note})
    return option


def as_number(value: Any) -> float | None:
    """A cell as a float, or None when it is not a number (booleans are not numbers)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def split_names(text: str) -> list[str]:
    """'a, b,c' -> ['a', 'b', 'c']."""
    return [part.strip() for part in text.split(",") if part.strip()]
