"""A Training step holds its input data, its model and the recipe it trains with; the hyperparameters are the recipe's.

A pipeline saved before that (or written by hand, a template or the SDK) may carry hyperparameters on the step itself.
``move_to_recipes`` moves them into a new recipe of the project and points the step at it, so the builder, which shows
only the step's own fields (the catalog's ``stepFields``), still shows where every value comes from. A step that already
names a recipe keeps its own values: the recipe wins over them at run start, as before.

Plain module: the caller passes the function that stores a recipe.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from backend.core.features.training import recipes
from backend.core.features.training.recipes import RecipeError

logger = logging.getLogger(__name__)

# ``create(name, settings)`` stores a recipe with those settings and no bindings and returns it (with ``id``).
CreateRecipe = Callable[[str, dict[str, Any]], dict[str, Any]]


def step_keys() -> set[str]:
    """The keys a Training step keeps: the catalog's ``stepFields``."""
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    stage = next(s for s in stage_catalog() if s["id"] == recipes.TRAINING_STAGE)
    return set(stage.get("stepFields") or [])


def hyperparameters(settings: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    """The step's settings that belong in a recipe: recipe settings not kept on the step, set to a non-default value."""
    fields = {f["key"]: f for f in recipes.training_fields()}
    movable = recipes.setting_keys() - keep
    return {
        k: v
        for k, v in settings.items()
        if k in movable and v not in (None, "") and v != fields.get(k, {}).get("default")
    }


def move_to_recipes(
    document: dict[str, Any], pipeline_name: str, create: CreateRecipe
) -> tuple[dict[str, Any], list[str]]:
    """``(document, recipe ids)``: every Training step without a recipe whose settings hold hyperparameters gets a new
    recipe with them and names it (latest revision); the moved keys, and keys equal to their default, leave the step.
    A step whose values the recipe would refuse (``RecipeError``) is left as it is and logged: saving is not blocked."""
    keep = step_keys()
    movable = recipes.setting_keys() - keep
    created: list[str] = []
    nodes = []
    for node in document.get("nodes") or []:
        settings = node.get("settings") if isinstance(node, dict) else None
        if node.get("type") != recipes.TRAINING_STAGE or not isinstance(settings, dict) or settings.get("recipe"):
            nodes.append(node)
            continue
        held = hyperparameters(settings, keep)
        if not held:
            nodes.append(node)
            continue
        name = f"{pipeline_name} · {node.get('name') or node.get('id')}"
        try:
            recipe = create(name, recipes.validate_settings(held))
        except RecipeError as exc:
            logger.warning("Training step %s of %r keeps its own settings: %s", node.get("id"), pipeline_name, exc)
            nodes.append(node)
            continue
        created.append(str(recipe["id"]))
        rest = {k: v for k, v in settings.items() if k not in movable}
        nodes.append({**node, "settings": {**rest, "recipe": recipe["id"], "recipe_revision": "latest"}})
        logger.info("Training step %s of %r: settings moved to recipe %s", node.get("id"), pipeline_name, recipe["id"])
    return ({**document, "nodes": nodes} if created else document), created
