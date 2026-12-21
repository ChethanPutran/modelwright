"""A recipe seeded from a saved pipeline: what the pipeline already says about the model, the dataset and each stage.

A recipe stays its own, reusable thing (it can be swept, compared and attached to other pipelines); the pipeline only
gives it its first values. The functions here read a pipeline document and return plain dicts; they touch no store, so
the dataset lookup is passed in.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from backend.core.features.training import recipes
from backend.core.features.training.recipes import RecipeError

logger = logging.getLogger(__name__)

# Stages that carry no settings a recipe could hold: they point at something else or are the pipeline's own plumbing.
SKIPPED_STAGES = {"model_graph", "data_pipeline"}


def _changed(settings: dict[str, Any], fields: list[dict[str, Any]]) -> dict[str, Any]:
    """The settings that differ from the catalog default and are not empty."""
    defaults = {f["key"]: f.get("default") for f in fields}
    return {k: v for k, v in settings.items() if k in defaults and v not in (None, "") and v != defaults[k]}


def _dataset_path(nodes: list[dict[str, Any]]) -> str | None:
    """The first literal dataset path some step reads (a path typed into the step, not an upstream reference)."""
    for node in nodes:
        path = (node.get("settings") or {}).get("dataset_path")
        if isinstance(path, str) and path and not path.startswith("@"):
            return path
    return None


def recipe_parts(
    document: dict[str, Any], find_dataset: Callable[[str], dict[str, Any] | None]
) -> tuple[dict[str, Any], list[str]]:
    """``({settings, stages, bindings}, notes)`` for the pipeline's ``document``.

    ``find_dataset(path)`` returns the dataset (with its ``id`` and ``version``) that holds a path, or None. ``notes``
    say what could not be carried over, for the caller to log or show. ``RecipeError`` when the pipeline has no
    Training step."""
    nodes = [n for n in document.get("nodes") or [] if isinstance(n, dict) and not n.get("draft")]
    training = next((n for n in nodes if n.get("type") == recipes.TRAINING_STAGE), None)
    if training is None:
        raise RecipeError("The pipeline has no Training step to make a recipe from")
    notes: list[str] = []
    tsettings = dict(training.get("settings") or {})
    fields = [f for f in recipes.training_fields() if f["key"] in recipes.setting_keys()]
    held = _changed(tsettings, fields)
    if "target_column" not in held and any(n.get("type") == "model_graph" for n in nodes):
        # A graph recipe's column to predict is usually set on the Featurize step; the recipe asks for it again otherwise.
        column = next(
            (str(n["settings"]["target_column"]) for n in nodes if (n.get("settings") or {}).get("target_column")),
            None,
        )
        if column:
            held["target_column"] = column
    settings = recipes.validate_settings(held)

    bindings: dict[str, Any] = {k: None for k in recipes.BINDING_FIELDS}
    graph_node = next((n for n in nodes if n.get("type") == "model_graph"), None)
    if graph_node is not None:
        gsettings = graph_node.get("settings") or {}
        bindings["model_graph_id"] = gsettings.get("model_graph") or None
        bindings["graph_revision"] = gsettings.get("graph_revision") or None
    if tsettings.get("model_name"):
        bindings["model_name"] = tsettings["model_name"]

    path = _dataset_path(nodes)
    if path:
        dataset = find_dataset(path)
        if dataset:
            bindings["dataset_id"] = dataset["id"]
            bindings["dataset_version"] = dataset.get("version")
        else:
            notes.append(f"The dataset path {path!r} is not an uploaded dataset, so the recipe has no dataset bound")

    stages: dict[str, dict[str, Any]] = {}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        by_type.setdefault(str(node.get("type")), []).append(node)
    for stage, members in by_type.items():
        if stage == recipes.TRAINING_STAGE or stage in SKIPPED_STAGES:
            continue
        try:
            fields_of_stage = recipes.stage_fields(stage)
        except RecipeError:
            notes.append(f"Stage {stage!r} is not in the catalog, so its settings were left out")
            continue
        for node in members:
            held = _changed(dict(node.get("settings") or {}), fields_of_stage)
            if not held:
                continue
            key = stage if len(members) == 1 else f"{stage}@{node.get('id')}"
            try:
                stages[key] = recipes.validate_stage_settings(stage, held)
            except RecipeError as exc:
                notes.append(f"{key}: left out ({exc})")
    return {"settings": settings, "stages": stages, "bindings": bindings}, notes
