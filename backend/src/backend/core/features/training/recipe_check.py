"""Check a recipe against a saved pipeline (D22 §4.4). A check reports; it never rewrites or blocks.

A recipe holds the settings of a training step. When the pipeline it is used in changes (a step added, removed or
retyped), or the training stage drops a setting, the recipe is *checked*: what no longer fits is listed so the author
decides. Pure functions over the recipe's settings and the pipeline document.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.training.recipes import RecipeError, setting_keys, validate_settings


def _settings_of(node: dict[str, Any]) -> dict[str, Any]:
    found = node.get("settings") if isinstance(node.get("settings"), dict) else node.get("config")
    return found if isinstance(found, dict) else {}


def check_recipe(
    recipe: dict[str, Any], document: dict[str, Any], pipeline_revision: int | None = None
) -> dict[str, Any]:
    """The report of ``recipe`` (a stored record) against a pipeline ``document`` of ``nodes`` with ``type`` and
    ``settings``: the steps that use it, steps that cannot, training steps without a recipe, and settings the
    training stage no longer accepts."""
    nodes = [n for n in document.get("nodes") or [] if isinstance(n, dict)]
    named = [n for n in nodes if _settings_of(n).get("recipe") == recipe["id"]]
    uses = [n for n in named if n.get("type") == "training"]
    incompatible = [
        {
            "node": n.get("id"),
            "name": n.get("name"),
            "type": n.get("type"),
            "problem": "a recipe configures a training step; this step is a different type",
        }
        for n in named
        if n.get("type") != "training"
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
    problems = [*incompatible, *unbound]
    if not uses:
        problems.insert(0, {"node": None, "name": None, "problem": "no training step of this pipeline uses the recipe"})
    return {
        "recipe_id": recipe["id"],
        "recipe_revision": recipe.get("revision"),
        "pipeline_revision": pipeline_revision,
        "ok": not problems and not orphaned and invalid is None,
        "steps_using_recipe": [{"node": n.get("id"), "name": n.get("name")} for n in uses],
        "problems": problems,
        "orphaned_settings": orphaned,
        "invalid_settings": invalid,
    }
