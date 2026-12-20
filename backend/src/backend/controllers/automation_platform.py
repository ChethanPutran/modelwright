"""The platform as automations see it (``core/features/automations/platform.Platform``): runs and their start from the
orchestrator, saved pipelines from the workspace store, datasets from the upload store, and the model registry."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any

from backend.common.enums import JobPriority
from backend.controllers.pipeline_controller import PipelineController
from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.automations.catalog import LOWER_IS_BETTER
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.registry.service import ModelRegistry
from backend.core.features.registry.store import RegistryError, get_registry_store
from backend.core.features.workspace import definitions
from backend.core.features.workspace.store import get_workspace_store
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)

RUNS_READ = 50
MODEL_STEPS = ("training", "finetuning", "optimization")
AUTOMATION_USER = "automation"


def _view(run: dict[str, Any]) -> dict[str, Any]:
    status = run.get("status")
    return {
        "execution_id": str(run.get("execution_id")),
        "pipeline_id": run.get("pipeline_id"),
        "status": getattr(status, "value", status),
        "ended_at": run.get("ended_at"),
        "run_number": run.get("run_number"),
        "error": run.get("error"),
        "steps": run.get("steps") or [],
    }


def _model_path(run: dict[str, Any]) -> str | None:
    """The model the run produced: the last training, fine-tuning or optimization step's ``model_path``.

    The folder the step wrote wins over its copy in the artifact store (``artifacts``, ARTIFACT_STORE=s3): the
    registry reads a version's model from the folder (ISS-0352)."""
    found = None
    for step in run.get("steps") or []:
        outputs = {**(step.get("artifacts") or {}), **(step.get("outputs") or {})}
        if step.get("job_type", step.get("type")) in MODEL_STEPS and outputs.get("model_path"):
            found = str(outputs["model_path"])
    return found


class AutomationPlatform:
    """Implements ``Platform`` over the running server's stores."""

    def __init__(self, orchestrator: PipelineOrchestrator, datasets: DatasetStore) -> None:
        self.orchestrator = orchestrator
        self.dataset_store = datasets

    async def runs(self, project_id: str) -> list[dict[str, Any]]:
        runs = await self.orchestrator.list_executions_with_history(RUNS_READ, project_id)
        return [_view(r) for r in runs]

    async def run(self, execution_id: str) -> dict[str, Any] | None:
        found = await self.orchestrator.execution_snapshot(execution_id)
        return _view(found) if found is not None else None

    async def drift(self, project_id: str, deployment_id: str, since: datetime) -> list[dict[str, Any]]:
        from backend.core.features.monitoring.store import get_monitoring_store
        from backend.core.features.registry.store import get_registry_store
        from backend.core.features.rollouts import get_rollout_store
        from backend.dependencies import ship

        run_store = self.orchestrator.run_store
        if run_store is None:
            raise RuntimeError("the run store did not start")
        monitoring = get_monitoring_store()
        deployments = ship.get_deployments(run_store, get_registry_store(), monitoring, get_rollout_store())
        step = await deployments.step(project_id, deployment_id)
        return await monitoring.drift(str(step["job_id"]), since)

    async def model_status(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        from backend.core.features.monitoring.store import get_monitoring_store
        from backend.core.features.registry.model_files import model_uri_of
        from backend.core.features.registry.store import get_registry_store
        from backend.core.features.rollouts import get_rollout_store
        from backend.dependencies import ship

        run_store = self.orchestrator.run_store
        if run_store is None:
            raise RuntimeError("the run store did not start")
        deployments = ship.get_deployments(
            run_store, get_registry_store(), get_monitoring_store(), get_rollout_store()
        )
        step = await deployments.step(project_id, deployment_id)
        uri = model_uri_of(step)
        if not uri:
            raise LookupError(f"Deployment {deployment_id} has no model to check")
        return await self.orchestrator.artifact_status(uri, project_id)

    async def pipelines(self, project_id: str) -> dict[str, str]:
        return {d["id"]: d["name"] for d in await get_workspace_store().list_definitions(project_id)}

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.dataset_store.list, project_id)

    async def item_count(self, meta: dict[str, Any]) -> int | None:
        return await asyncio.to_thread(explorer.item_count, meta)

    async def quality_problems(self, meta: dict[str, Any]) -> list[str]:
        checks = await asyncio.to_thread(explorer.quality_checks, meta)
        return [c["summary"] for c in checks if c["status"] != "good"]

    async def start_pipeline(self, project_id: str, pipeline_id: str, run_as: str) -> str:
        saved = await get_workspace_store().get_definition(project_id, pipeline_id)
        pipeline_json = definitions.pipeline_json(saved["name"], saved["document"])
        result = await PipelineController(self.orchestrator).execute_pipeline_definition(
            pipeline_json=pipeline_json,
            user_id=AUTOMATION_USER,
            priority=JobPriority.NORMAL,
            project_id=project_id,
            pipeline_id=pipeline_id,
            origin={"pipeline_revision": saved.get("revision")},
        )
        logger.info("Automation (%s) started run %s of %s", run_as, result["execution_id"], pipeline_id)
        return str(result["execution_id"])

    def _registry(self) -> ModelRegistry:
        store = self.orchestrator.run_store
        if store is None:
            raise RuntimeError("the run store did not start")
        registry = get_registry_store()
        return ModelRegistry(store, registry, EvaluationReports(store, registry))

    async def promote_if_better(
        self, project_id: str, execution_id: str, model_name: str, metric: str
    ) -> tuple[str, str]:
        run = await self.run(execution_id)
        model_uri = _model_path(run or {})
        if model_uri is None:
            return "failed", "Failed: the run produced no model"
        registry = self._registry()
        try:
            version = await registry.add_version(
                project_id, model_name, model_uri, None, "Added by an automation", AUTOMATION_USER
            )
            model = await registry.get_model(project_id, model_name)
        except RegistryError as exc:
            return "failed", f"Failed: {exc}"
        new = (version.get("metrics") or {}).get(metric)
        production = next((v for v in model["versions"] if v["stage"] == "production"), None)
        current = ((production or {}).get("metrics") or {}).get(metric)
        if new is None:
            return "kept_for_review", f"Kept v{version['version']} for review (no {metric} for the new model)"
        if production is not None and current is None:
            return "kept_for_review", f"Kept v{version['version']} for review (production has no {metric})"
        if production is not None and current is not None:
            better = new <= current if metric in LOWER_IS_BETTER else new >= current
            if not better:
                return "kept_for_review", f"Kept v{version['version']} for review ({metric} {new:.4g} vs {current:.4g})"
        await registry.update_version(project_id, model_name, version["version"], "production", None)
        return "promoted", f"Promoted v{version['version']}"
