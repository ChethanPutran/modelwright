"""Pipeline stages that plugins add (D27 §5, kind ``stage``).

Every plugin stage runs as one node type, ``plugin_stage``, whose job carries the stage id and the step's settings;
one handler (``core/features/stages/plugin_stage.py``) looks the stage up and runs it. Nothing about a plugin stage is
hardcoded in the engine, the pipeline model or the frontend: the stage catalog lists it with the fields it declares.

Inputs and outputs follow the artifact resolver's rules: ``inputs`` name the settings fields that take an upstream
artifact of a kind (empty fields are filled from the nearest step that made one), and a run returns
``{"artifacts": {kind: path}}`` for the steps after it (the handler keeps each under its kind in the step's result,
with the kinds under ``produced``, since ``artifacts`` is where the artifact store records its uploaded copies).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.engines.ml.registry import Registry
from backend.core.engines.ml.runtime.hooks import RunHooks

PLUGIN_STAGE_NODE_TYPE = "plugin_stage"


@dataclass(frozen=True)
class StageInput:
    """A settings field that takes an upstream artifact of ``kind`` (data, model, tokenizer, ...)."""

    field: str
    kind: str
    required: bool = True


@dataclass(frozen=True)
class StageContext:
    """What a plugin stage's ``run`` gets besides its settings."""

    output_dir: Path  # a fresh folder for what it writes
    hooks: RunHooks  # report progress; check pause and stop with hooks.control()
    project_id: str
    execution_id: str | None = None  # the run the step belongs to


@dataclass(frozen=True)
class PluginStage:
    """``run(settings, context)`` returns ``{"artifacts": {kind: path}, "summary": str, "views": [...], ...}``
    (``views``: optional, what the Runs screen shows with the core's viewers, ``viewers.py``); ``fields`` and
    ``advanced_fields`` are stage-catalog field dicts (key, label, type, default, options, ...), whose keys must be
    fields of ``config``."""

    id: str
    name: str
    config: type[BaseModel]
    run: Callable[[Any, StageContext], dict[str, Any]]
    fields: list[dict[str, Any]]
    advanced_fields: list[dict[str, Any]] = field(default_factory=list)
    inputs: list[StageInput] = field(default_factory=list)
    produces: list[str] = field(default_factory=list)  # artifact kinds its result names
    color: str = "#64748b"
    icon: str = "plugins"  # a name of the UI's designIcons drawings


PLUGIN_STAGES: Registry[PluginStage] = Registry("pipeline stage")


def catalog_entry(stage: PluginStage) -> dict[str, Any]:
    """The stage as ``GET /pipelines/stages`` lists it."""
    return {
        "id": stage.id,
        "name": stage.name,
        "color": stage.color,
        "icon": stage.icon,
        "produces": [
            {"kind": kind, "key": kind, "label": kind.replace("_", " ").capitalize()} for kind in stage.produces
        ],
        "requires": [i.kind for i in stage.inputs if i.required],
        "fields": stage.fields,
        "advancedFields": stage.advanced_fields,
        "plugin": True,
    }


def palette_group() -> dict[str, Any] | None:
    """The builder palette's group of plugin stages, or None when no plugin adds one."""
    items = [{"label": s.name, "stage": s.id, "icon": s.icon} for s in map(PLUGIN_STAGES.get, PLUGIN_STAGES)]
    return {"id": "plugins", "label": "From plugins", "items": items} if items else None


def node_type_for(stage_id: str, built_in: dict[str, str]) -> str:
    """The node type of a step: a built-in stage's own, ``plugin_stage`` for a plugin's, else the id as it is."""
    return PLUGIN_STAGE_NODE_TYPE if stage_id in PLUGIN_STAGES else built_in.get(stage_id, stage_id)


def check_stage(stage: PluginStage) -> list[str]:
    """Problems of a stage's declaration; empty when it can be registered."""
    known = set(stage.config.model_fields)
    keys = [f.get("key") for f in [*stage.fields, *stage.advanced_fields]]
    problems = [f"field {k!r} is not in the config" for k in keys if k not in known]
    problems += [f"input {i.field!r} is not in the config" for i in stage.inputs if i.field not in known]
    return problems
