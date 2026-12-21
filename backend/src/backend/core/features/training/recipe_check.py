"""Check a recipe against a saved pipeline (D22 §4.4). A check reports; it never rewrites or blocks.

A recipe holds the settings of a training step. When the pipeline it is used in changes (a step added, removed or
retyped), or the training stage drops a setting, the recipe is *checked*: what no longer fits is listed so the author
decides. Pure functions over the recipe's settings and the pipeline document.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.training.recipes import (
    RecipeError,
    setting_keys,
    split_stage_key,
    stage_fields,
    validate_settings,
)


def _settings_of(node: dict[str, Any]) -> dict[str, Any]:
    found = node.get("settings") if isinstance(node.get("settings"), dict) else node.get("config")
    return found if isinstance(found, dict) else {}


# Steps whose settings a recipe does not hold: training is the recipe itself, the others point at something else.
NOT_COVERED = {"training", "model_graph", "data_pipeline"}


def _has_settings(stage: str) -> bool:
    try:
        return bool(stage_fields(stage))
    except RecipeError:
        return False


def check_recipe(
    recipe: dict[str, Any], document: dict[str, Any], pipeline_revision: int | None = None
) -> dict[str, Any]:
    """The report of ``recipe`` (a stored record) against a pipeline ``document`` of ``nodes`` with ``type`` and
    ``settings``: the steps that use it, steps that cannot, training steps without a recipe, and settings the
    training stage no longer accepts."""
    nodes = [n for n in document.get("nodes") or [] if isinstance(n, dict)]
    named = [n for n in nodes if _settings_of(n).get("recipe") == recipe["id"]]
    entries = recipe.get("stages") or {}
    ids = {n.get("id") for n in nodes}
    held = {split_stage_key(k)[0] for k in entries}  # stages the recipe holds settings for besides training
    uses = [n for n in named if n.get("type") == "training" or n.get("type") in held]
    incompatible = [
        {
            "node": n.get("id"),
            "name": n.get("name"),
            "type": n.get("type"),
            "problem": "the recipe holds no settings for this type of step",
        }
        for n in named
        if n.get("type") != "training" and n.get("type") not in held
    ]
    unbound = [
        {
            "node": n.get("id"),
            "name": n.get("name"),
            "problem": "no recipe: it runs on its own settings and stage defaults",
        }
        for n in nodes
        if n.get("type") == "training" and not _settings_of(n).get("recipe")
    ]
    settings = recipe.get("settings") or {}
    orphaned = sorted(set(settings) - setting_keys())
    invalid: str | None = None
    try:
        validate_settings({k: v for k, v in settings.items() if k not in orphaned})
    except RecipeError as exc:
        invalid = str(exc)
    orphaned_stages: dict[str, list[str]] = {}
    missing_nodes = []
    for stage, held_settings in entries.items():
        name, node = split_stage_key(stage)
        if node is not None and node not in ids:
            missing_nodes.append({"node": node, "name": None, "problem": f"the recipe has settings for step {node!r}, which this pipeline does not have"})
        try:
            accepted = {f["key"] for f in stage_fields(name)}
        except RecipeError:
            orphaned_stages[stage] = sorted(held_settings)  # the stage itself is gone
            continue
        gone = sorted(set(held_settings) - accepted)
        if gone:
            orphaned_stages[stage] = gone
    types_here = {n.get("type") for n in nodes}
    unused = sorted(
        k for k in entries if (split_stage_key(k)[1] not in ids if split_stage_key(k)[1] else split_stage_key(k)[0] not in types_here)
    )
    covered = {k for k in entries}
    uncovered = [
        {"node": n.get("id"), "name": n.get("name"), "type": n.get("type")}
        for n in nodes
        if n.get("type") not in NOT_COVERED
        and n.get("type") not in {split_stage_key(k)[0] for k in covered if split_stage_key(k)[1] is None}
        and f"{n.get('type')}@{n.get('id')}" not in covered
        and _has_settings(str(n.get("type")))
    ]
    problems = [*incompatible, *unbound, *missing_nodes]
    if not uses:
        problems.insert(0, {"node": None, "name": None, "problem": "no training step of this pipeline uses the recipe"})
    return {
        "recipe_id": recipe["id"],
        "recipe_revision": recipe.get("revision"),
        "pipeline_revision": pipeline_revision,
        "ok": not problems and not orphaned and not orphaned_stages and invalid is None,
        "steps_using_recipe": [{"node": n.get("id"), "name": n.get("name")} for n in uses],
        "problems": problems,
        "orphaned_settings": orphaned,
        "orphaned_stage_settings": orphaned_stages,
        "unused_stages": unused,
        "uncovered_steps": uncovered,
        "invalid_settings": invalid,
    }
