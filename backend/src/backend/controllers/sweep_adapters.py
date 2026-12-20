"""The sweep runner's ports over the platform: trials run through the pipeline orchestrator, recipes come from the
recipe controller (``core/features/sweeps/ports.py``)."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from backend.common.enums import JobPriority
from backend.controllers.pipeline_controller import PipelineController
from backend.controllers.recipe_controller import RecipeController
from backend.core.features.sweeps.models import SweepError
from backend.core.features.training import recipes
from backend.core.features.workspace import definitions
from backend.core.features.workspace.store import DefinitionNotFoundError, get_workspace_store

logger = logging.getLogger(__name__)

RUNNING_STEP = ("pending", "running", "queued", "retrying", "paused")


class OrchestratorTrialLauncher:
    """Runs trials as pipeline executions of the process's orchestrator."""

    def __init__(self, orchestrator: Any) -> None:
        self.orchestrator = orchestrator

    async def start(self, pipeline_json: dict[str, Any], project_id: str, user_id: str | None) -> str:
        origin = pipeline_json.get("origin") or {}
        result = await PipelineController(self.orchestrator).execute_pipeline_definition(
            pipeline_json=pipeline_json,
            user_id=user_id,
            priority=JobPriority.NORMAL,
            project_id=project_id,
            pipeline_id=origin.get("pipeline_id"),  # a trial of a saved pipeline is a run of it
        )
        return str(result["execution_id"])

    async def snapshot(self, execution_id: str) -> dict[str, Any] | None:
        snapshot: dict[str, Any] | None = await self.orchestrator.execution_snapshot(execution_id)
        return snapshot

    async def control(self, execution_id: str, action: str) -> None:
        """Pause/resume the run; stop its unfinished steps (the trainer stops at its next check, then the run ends)."""
        try:
            if action != "stop":
                await self.orchestrator.control_execution(UUID(execution_id), action)
                return
            snapshot = await self.snapshot(execution_id) or {}
            for step in snapshot.get("steps") or []:
                if step.get("status") in RUNNING_STEP:
                    await self.orchestrator.control_node(UUID(execution_id), str(step["node_id"]), "stop")
        except (KeyError, ValueError) as exc:  # the run finished or is no longer in memory: nothing to control
            logger.info("Run %s: %s not applied (%s)", execution_id, action, exc)


class RecipeControllerSource:
    """Recipes and their training pipelines from the recipe controller."""

    def __init__(self, controller: RecipeController) -> None:
        self.controller = controller

    def recipe(self, recipe_id: str, project_id: str) -> dict[str, Any]:
        return self.controller.store.get(recipe_id, project_id)

    def recipe_at(self, recipe_id: str, project_id: str, revision: int) -> dict[str, Any]:
        return self.controller.store.get_revision(recipe_id, project_id, revision)

    def validate(self, settings: dict[str, Any]) -> dict[str, Any]:
        return recipes.validate_settings(settings)

    def pipeline(self, recipe: dict[str, Any], settings: dict[str, Any], name: str) -> dict[str, Any]:
        pipeline = self.controller.pipeline_json({**recipe, "settings": settings}, evaluate=False)
        # A sweep's trials are unattended runs: the recipe revision is pinned, not "latest" (D22 §4.2).
        origin = {**(pipeline.get("origin") or {})}
        if isinstance(origin.get("recipe"), dict):
            origin["recipe"] = {**origin["recipe"], "requested": "pinned"}
        return {**pipeline, "name": name, "origin": origin}

    def setting_label(self, key: str) -> str | None:
        field = next((f for f in recipes.training_fields() if f["key"] == key), None)
        if field is None or key in recipes.BINDING_KEYS:
            return None
        return str(field.get("label") or key)


def _names_recipe(node: dict[str, Any], recipe_id: str) -> bool:
    settings = node.get("settings")
    return node.get("type") == "training" and isinstance(settings, dict) and settings.get("recipe") == recipe_id


class WorkspacePipelineSource:
    """Saved pipelines for sweeps: a trial is the pipeline with its training step's recipe pinned and the trial's
    parameters overlaid as overrides (D22 §4.5)."""

    async def check(self, pipeline_id: str, project_id: str, recipe_id: str) -> int:
        try:
            saved = await get_workspace_store().get_definition(project_id, pipeline_id)
        except DefinitionNotFoundError as exc:
            raise SweepError(str(exc)) from exc
        if not any(_names_recipe(n, recipe_id) for n in saved["document"].get("nodes") or [] if isinstance(n, dict)):
            raise SweepError("No training step of that pipeline uses the sweep's recipe; name the recipe on the step")
        return int(saved["revision"])

    async def trial_pipeline(
        self, pipeline_id: str, revision: int, project_id: str, recipe: dict[str, Any], params: dict[str, Any], name: str
    ) -> dict[str, Any]:
        try:
            saved = await get_workspace_store().get_revision(project_id, pipeline_id, revision)
        except DefinitionNotFoundError as exc:
            raise LookupError(str(exc)) from exc
        document = {
            **saved["document"],
            "nodes": [
                {
                    **n,
                    "settings": {
                        **(n.get("settings") or {}),
                        "recipe_revision": str(recipe["revision"]),
                        "recipe_overrides": dict(params),
                    },
                }
                if isinstance(n, dict) and _names_recipe(n, recipe["id"])
                else n
                for n in saved["document"].get("nodes") or []
            ],
        }
        pipeline = definitions.pipeline_json(name, document)
        return {**pipeline, "origin": {"pipeline_id": pipeline_id, "pipeline_revision": revision}}
