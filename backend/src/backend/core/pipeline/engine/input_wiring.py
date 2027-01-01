"""Which step supplies each input of each step, before anything runs.

``artifact_resolver.resolve_job_inputs`` fills a step's inputs when it starts: an ``@stage:<id>:<output>`` reference,
a literal path, or else the nearest upstream step that produces the right kind of artifact. This module does the same
on a pipeline document, so the canvas can draw an arrow from every step a step depends on and the inspector can say
what each input is. It reads the same tables (``INPUT_FIELDS``, ``NODE_OUTPUTS``), so the two cannot drift apart.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from backend.core.pipeline.engine.artifact_resolver import (
    FORM_NAMES,
    INPUT_FIELDS,
    KIND_ALIASES,
    NODE_OUTPUTS,
    UNUSED_WITH,
)
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES
from backend.core.pipeline.engine.rerun import STAGE_NODE_TYPES
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.utils.artifact_refs import parse_artifact_ref

# A stage id whose job type has another name in ``INPUT_FIELDS``.
_JOB_TYPE_OF_STAGE = {"preprocessing": "data_processing"}

Status = Literal["wired", "literal", "missing", "optional"]


class StepInput(BaseModel):
    field: str
    label: str
    kind: str
    required: bool
    status: Status
    source_id: str | None = None
    source_name: str | None = None
    literal: str | None = None
    direct: bool = False  # an arrow already joins the supplier to this step


def _kinds_of(node: dict[str, Any]) -> set[str]:
    """The kinds of artifact a step makes; Fine-tuning makes a reward model or a language model, by its method."""
    stage = str(node.get("type"))
    kinds = {KIND_ALIASES.get(k, k) for k in NODE_OUTPUTS.get(STAGE_NODE_TYPES.get(stage, ""), {})}
    if stage in PLUGIN_STAGES:  # a plugin's stage (D27 §5) makes the kinds it declares
        kinds |= {KIND_ALIASES.get(k, k) for k in PLUGIN_STAGES.get(stage).produces}
    if stage == "finetuning":
        kinds &= {"reward_model" if (node.get("settings") or {}).get("method") == "reward_model" else "model"}
    return kinds


def _ancestors_nearest_first(target: str, parents: dict[str, list[str]]) -> list[str]:
    seen: set[str] = set()
    order: list[str] = []
    frontier = [target]
    while frontier:
        nxt: list[str] = []
        for node in frontier:
            for parent in parents.get(node, []):
                if parent not in seen and parent != target:
                    seen.add(parent)
                    order.append(parent)
                    nxt.append(parent)
        frontier = nxt
    return order


def explain_inputs(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, list[StepInput]]:
    """``{step id: its inputs}`` for the steps of a pipeline document (``nodes`` with ``id``, ``type``, ``name`` and
    ``settings``; ``edges`` with ``source`` and ``target``)."""
    by_id = {str(n["id"]): n for n in nodes}
    parents: dict[str, list[str]] = {}
    for edge in edges:
        parents.setdefault(str(edge["target"]), []).append(str(edge["source"]))
    labels = {
        s["id"]: {f["key"]: f.get("label") for f in [*s.get("fields", []), *s.get("advancedFields", [])]}
        for s in stage_catalog()
    }
    result: dict[str, list[StepInput]] = {}
    for node_id, node in by_id.items():
        stage = str(node.get("type"))
        settings = node.get("settings") or {}
        ancestors = _ancestors_nearest_first(node_id, parents)
        direct = set(parents.get(node_id, []))
        items: list[StepInput] = []
        job_type = _JOB_TYPE_OF_STAGE.get(stage, stage)
        unused = UNUSED_WITH.get(job_type, {})
        for path, kind, required in INPUT_FIELDS.get(job_type, []):
            if path in unused and settings.get(unused[path]):
                continue
            job_name = path.rsplit(".", 1)[-1]
            key = next((form for form, job in FORM_NAMES.get(stage, {}).items() if job == job_name), job_name)
            label = labels.get(stage, {}).get(key) or key.replace("_", " ").capitalize()
            current = settings.get(key) or settings.get(job_name)
            ref = parse_artifact_ref(current)
            source = ref.stage_id if ref and ref.stage_id in by_id and ref.stage_id != node_id else None
            if source is None and not ref and current:
                items.append(
                    StepInput(
                        field=key, label=label, kind=kind, required=required, status="literal", literal=str(current)
                    )
                )
                continue
            if source is None:
                source = next(
                    (a for a in ancestors if a in by_id and kind in _kinds_of(by_id[a])), None
                )
                # Whether an optional artifact exists (a tokenizer of Featurize, say) is known only at run time, so it
                # is claimed only when an arrow joins the two steps.
                if source is not None and not required and source not in direct:
                    source = None
            if source is None:
                items.append(
                    StepInput(
                        field=key,
                        label=label,
                        kind=kind,
                        required=required,
                        status="missing" if required else "optional",
                    )
                )
                continue
            items.append(
                StepInput(
                    field=key,
                    label=label,
                    kind=kind,
                    required=required,
                    status="wired",
                    source_id=source,
                    source_name=str(by_id[source].get("name") or source),
                    direct=source in direct,
                )
            )
        result[node_id] = items
    return result
