"""Create forms (ISS-0208): the fields of a "New …" dialog, served by ``GET /<area>/create-form`` so the screen draws
them without hardcoding choices. Fixed choices come from the request contract's ``Literal`` fields
(``literal_options``) or a backend registry; choices among the project's objects (datasets, recipes, model graphs,
model artifacts) are named by ``source`` and filled by the screen from the matching list endpoint."""

from __future__ import annotations

import typing
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from backend.api.schemas.base import Contract


class FormOption(Contract):
    value: Any
    label: str


class FormField(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "queue_order",
        "label": "Queue order",
        "type": "select",
        "options": [{"value": "sequential", "label": "Sequential"}, {"value": "random", "label": "Random"}],
        "default": "sequential",
        "required": True,
        "help": None,
        "source": None,
        "min": None,
        "max": None,
        "item_fields": None,
    }
    key: str = Field(description="request field; a dotted key ('objective.metric') sets a nested field")
    label: str
    type: Literal["text", "number", "select", "multiselect", "tags", "rows"] = Field(
        description="tags: a free list of strings; rows: a list of objects whose fields are item_fields"
    )
    options: list[FormOption] | None = Field(default=None, description="fixed choices of a select or multiselect")
    default: Any = None
    required: bool = False
    help: str | None = None
    source: Literal["datasets", "recipes", "pipelines", "model_graphs", "model_artifacts", "secrets"] | None = Field(
        default=None, description="the project's objects to choose from, listed by the screen"
    )
    min: float | None = None
    max: float | None = None
    item_fields: list[FormField] | None = Field(default=None, description="the fields of one row of a rows field")
    show_when: dict[str, list[Any]] | None = Field(
        default=None,
        description="the field applies only while each listed form key holds one of its values ({'pruner.kind': "
        "['median']}); the screen hides it otherwise and the request leaves it out",
    )


class CreateForm(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"fields": [FormField.EXAMPLE]}
    fields: list[FormField]


def _label(value: str) -> str:
    return value.replace("_", " ").capitalize()


def literal_options(model: type[BaseModel], field: str, labels: dict[str, str] | None = None) -> list[FormOption]:
    """The choices of a ``Literal`` field of a request contract (labels default to the value in words)."""
    annotation = model.model_fields[field].annotation
    values = [a for a in typing.get_args(annotation) if a is not None]
    if values and typing.get_origin(values[0]) is Literal:  # Literal[...] | None
        values = list(typing.get_args(values[0]))
    elif typing.get_origin(annotation) is list:  # list[Literal[...]]
        values = list(typing.get_args(typing.get_args(annotation)[0]))
    return [FormOption(value=v, label=(labels or {}).get(str(v), _label(str(v)))) for v in values]
