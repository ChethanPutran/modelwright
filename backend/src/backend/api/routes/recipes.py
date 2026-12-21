"""Training recipes (d21 "TrainingRecipe"): saved training configurations, their editor form, and Run.

The models are the screen contracts (``api/schemas/recipes.py``); the logic is in ``controllers/recipe_controller.py``
and ``core/features/training/recipes.py``. Recipes belong to the request's project; one of another project is a 404.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request, Response

from backend.api.schemas.forms import CreateForm
from backend.api.schemas.recipes import (
    ExecutionAccepted,
    Recipe,
    RecipeEstimate,
    RecipeEstimateRequest,
    RecipeFormSection,
    RecipeFromPipeline,
    RecipeRunRequest,
    RecipeSummary,
    RecipeWrite,
)
from backend.controllers import create_forms, dependents
from backend.controllers.recipe_controller import get_recipe_controller
from backend.core.features.training import recipes
from backend.core.features.training.recipes import RecipeError, RecipeNotFoundError
from backend.core.features.workspace.store import DefinitionNotFoundError
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project

router = APIRouter(prefix="/recipes", tags=["recipes"])


# A past revision to read; empty or "latest" = the current one.
RevisionQuery = Annotated[str | None, Query(description="a past revision to read (empty or 'latest' = the current one)")]


def _not_found(recipe_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Recipe {recipe_id} not found")


@router.get("", response_model=list[RecipeSummary])
async def list_recipes(request: Request) -> list[dict[str, Any]]:
    """Saved recipes of the current project, most recently saved first."""
    controller = get_recipe_controller()
    keys = ("id", "name", "revision", "model_graph_id", "model_graph_name", "dataset_id", "dataset_name", "updated_at")
    views = [controller.view(r) for r in await controller.list_recipes(current_project(request))]
    return [{k: v.get(k) for k in keys} for v in views]


@router.post("", response_model=Recipe, status_code=201)
async def create_recipe(body: RecipeWrite, request: Request) -> dict[str, Any]:
    """Create a recipe from settings (or YAML) and its bindings; empty settings mean the stage defaults."""
    try:
        return await get_recipe_controller().create(body.model_dump(), current_project(request))
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/from-pipeline", response_model=Recipe, status_code=201)
async def create_recipe_from_pipeline(body: RecipeFromPipeline, request: Request) -> dict[str, Any]:
    """Create a recipe seeded from a saved pipeline: its Training step's settings, the graph and dataset it uses, and
    the settings of its other stages. The recipe is its own afterwards; the pipeline is not changed."""
    try:
        return await get_recipe_controller().create_from_pipeline(body.name, body.pipeline_id, current_project(request))
    except DefinitionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/forms/create", response_model=CreateForm)
async def get_create_form() -> CreateForm:
    """The fields of the New Recipe dialog."""
    return create_forms.recipe_form()


@router.get("/{recipe_id}", response_model=Recipe)
async def get_recipe(
    recipe_id: str, request: Request, revision: RevisionQuery = None
) -> dict[str, Any]:
    """A recipe with its settings, YAML, bindings and edits since its last run; with ``revision``, as it was then."""
    try:
        return await get_recipe_controller().get(recipe_id, current_project(request), revision)
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/stage-forms/{stage}", response_model=list[RecipeFormSection])
async def get_stage_form(stage: str, settings: str = "") -> list[dict[str, Any]]:
    """The editor's section for another stage's settings (D22 §4.1), from that stage's catalog fields."""
    import json

    try:
        current = json.loads(settings) if settings else {}
        return recipes.stage_form(recipes.split_stage_key(stage)[0], current if isinstance(current, dict) else {})
    except (ValueError, RecipeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{recipe_id}/pipelines")
async def recipe_pipelines(recipe_id: str, request: Request) -> list[dict[str, Any]]:
    """The saved pipelines with a step that names this recipe, for the link from a recipe or sweep to its pipeline."""
    from backend.core.features.workspace.pipeline_page import pipelines_using
    from backend.core.features.workspace.store import get_workspace_store

    project_id = current_project(request)
    try:
        await get_recipe_controller().get(recipe_id, project_id)
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    return pipelines_using(recipe_id, await get_workspace_store().list_definitions(project_id))


@router.get("/{recipe_id}/check")
async def check_recipe(recipe_id: str, pipeline_id: str, request: Request) -> dict[str, Any]:
    """The recipe checked against a saved pipeline: steps that use it, steps that cannot, training steps without a
    recipe, and settings the training stage no longer accepts (D22 §4.4). It reports and changes nothing."""
    try:
        return await get_recipe_controller().check(recipe_id, current_project(request), pipeline_id)
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    except DefinitionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{recipe_id}/tidy", response_model=Recipe)
async def tidy_recipe(recipe_id: str, request: Request) -> dict[str, Any]:
    """Save a new revision without the settings the training stage no longer accepts (D22 §4.4)."""
    try:
        return await get_recipe_controller().tidy(recipe_id, current_project(request))
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/{recipe_id}", response_model=Recipe)
async def save_recipe(recipe_id: str, body: RecipeWrite, request: Request) -> dict[str, Any]:
    """Save from the form (settings) or the YAML tab (yaml); changed settings or bindings make a new revision."""
    try:
        return await get_recipe_controller().save(recipe_id, body.model_dump(), current_project(request))
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{recipe_id}", status_code=204)
async def delete_recipe(
    recipe_id: str,
    request: Request,
    force: bool = Query(False, description="delete although something uses it (the users are then left pointing at nothing)"),
) -> Response:
    """Delete a recipe and its revision history; runs it started are kept. Refused with 409 while a saved pipeline
    names it, unless ``force`` is set."""
    project_id = current_project(request)
    users = await dependents.users_of_recipe(project_id, recipe_id)
    if users and not force:
        raise HTTPException(status_code=409, detail=dependents.refusal("recipe", users))
    try:
        record = await get_recipe_controller().delete(recipe_id, project_id)
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    annotate(request, resource_label=str(record.get("name") or recipe_id), summary="recipe deleted")
    return Response(status_code=204)


@router.get("/{recipe_id}/form", response_model=list[RecipeFormSection])
async def get_recipe_form(
    recipe_id: str, request: Request, revision: RevisionQuery = None
) -> list[dict[str, Any]]:
    """The editor's form: the training stage catalog's fields that apply to this recipe (or one of its revisions)."""
    try:
        return await get_recipe_controller().form(recipe_id, current_project(request), revision)
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{recipe_id}/run", response_model=ExecutionAccepted, status_code=202)
async def run_recipe(recipe_id: str, body: RecipeRunRequest, request: Request) -> dict[str, Any]:
    """Start a training pipeline (with an evaluation step when ``evaluate``) from the recipe's current revision."""
    if body.compute_target_id is not None:
        raise HTTPException(
            status_code=400,
            detail="Compute targets are not implemented yet; omit compute_target_id and the scheduler decides",
        )
    principal = current_principal(request)
    try:
        execution_id = await get_recipe_controller().run(
            recipe_id, current_project(request), body.evaluate, principal.user_id
        )
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    except (RecipeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"execution_id": execution_id}


@router.post("/{recipe_id}/estimate", response_model=RecipeEstimate)
async def estimate_recipe(recipe_id: str, body: RecipeEstimateRequest, request: Request) -> dict[str, Any]:
    """Formula estimate of the recipe: parameters, peak memory and its breakdown, steps, the learning-rate curve and
    the machines it fits on. Nothing runs, so time, throughput and cost are null."""
    try:
        return await get_recipe_controller().estimate(recipe_id, current_project(request), body.settings)
    except RecipeNotFoundError as exc:
        raise _not_found(recipe_id) from exc
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
