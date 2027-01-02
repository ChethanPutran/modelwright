"""Pipelines: validate, execute, inspect and instantiate templates through the orchestrator."""

import asyncio
import logging
from typing import Any
from uuid import UUID

from backend.common.enums import JobPriority, NodeType
from backend.common.job_models import BaseJob, JobFactory
from backend.controllers.base_controller import BaseController
from backend.core.engines.runs.models import Pipeline
from backend.core.features.data_pipelines import DocumentError
from backend.core.features.workspace.store import DefinitionNotFoundError
from backend.core.pipeline.engine.config import PipelineConfig
from backend.core.pipeline.engine.job_builder import StepSettingsError, build_job
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator
from backend.core.pipeline.engine.plugin_stages import node_type_for
from backend.core.pipeline.engine.repeat import validate as validate_repeats
from backend.core.pipeline.engine.rerun import REUSED_KEY, STAGE_NODE_TYPES
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)


def _problem(step_id: Any, step: str | None, field: str | None, message: str) -> dict[str, Any]:
    """One validation problem: of a step's field, of a step, or (no step) of the whole pipeline."""
    return {"step_id": str(step_id) if step_id is not None else None, "step": step, "field": field, "message": message}


def problem_text(problem: dict[str, Any]) -> str:
    """A problem as one line: 'Step 'Release': model_name: String should match pattern ...'."""
    where = f"Step {problem['step']!r}: " if problem.get("step") else ""
    field = f"{problem['field']}: " if problem.get("field") else ""
    return f"{where}{field}{problem['message']}"


class PipelineController(BaseController):
    """Controller for pipeline operations"""

    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        super().__init__(orchestrator)
    
    async def add_job(
        self,
        *,
        config: PipelineConfig,
        user_id: str | None = None,
        tags: list[str] | None = None,
        auto_execute: bool = True,
        **kwargs: Any
    ) -> dict[str, Any]:
        """
        Create a pipeline execution job
        
        Args:
            config: Pipeline configuration
            user_id: User ID
            tags: Optional tags for categorization
            auto_execute: Whether to automatically execute the job
        
        Returns:
            Job information
        """
        try:
            # Create pipeline job using factory
            job = JobFactory.create_pipeline_job(pipeline_config=config, **kwargs)
            metadata = JobFactory.create_job_metadata(
                name="Pipeline execution",
                node_type=NodeType.PIPELINE_EXE,
                job=job,
                description="Executing pipeline...",
                config=config.dict(),
                tags=tags or []
            )
            
            # Register job with orchestrator
            return await self.register(job, metadata, message="Pipeline job created successfully", auto_execute=auto_execute)
            
        except ValueError as e:
            logger.error(f"Failed to create pipeline job: {e}")
            raise

    async def validate_pipeline(self, pipeline_json: dict[str, Any], project_id: str = DEFAULT_PROJECT) -> dict[str, Any]:
        """What a run of this document would be refused for, without starting it.

        The recipes and data pipelines its steps name are resolved as a run resolves them; then every step's settings
        are checked against its stage's config (all steps, not only the first that fails); then, when the steps are
        sound, the graph itself (unknown types, cycles). Returns ``valid``, ``problems`` (each with ``step_id``,
        ``step``, ``field`` and ``message``; a problem of the whole pipeline has no step) and the node and edge counts.
        """
        counts = {"nodes": len(pipeline_json.get("nodes") or []), "edges": len(pipeline_json.get("edges") or [])}
        problems: list[dict[str, Any]] = []
        try:
            pipeline_json, _ = await self._with_recipes(pipeline_json, project_id)
            pipeline_json = await self._with_data_pipelines(pipeline_json, project_id)
        except ValueError as exc:  # an unknown recipe or data pipeline (RecipeError, DocumentError are ValueErrors)
            problems.append(_problem(None, None, None, str(exc)))
            return {"valid": False, "problems": problems, **counts}
        for node in pipeline_json.get("nodes") or []:
            if not isinstance(node, dict) or (node.get("metadata") or {}).get(REUSED_KEY):
                continue
            if node.get("job_id") or node.get("jobId"):
                continue  # a job the stage's own route made: its settings were checked when it was created
            name = str(node.get("name") or node.get("id") or "")
            try:
                build_job(str(node.get("type") or ""), node.get("config"), name)
            except StepSettingsError as exc:
                problems.extend(_problem(node.get("id"), name, field, message) for field, message in exc.problems)
        if problems:
            return {"valid": False, "problems": problems, **counts}
        try:
            pipeline = self._pipeline_from_definition(pipeline_json)
            self.orchestrator.pipeline_optimizer.optimize(pipeline)
        except ValueError as exc:  # an unknown node type, an edge to a missing step, a cycle
            logger.info("Pipeline definition is invalid: %s", exc)
            problems.append(_problem(None, None, None, str(exc)))
        return {"valid": not problems, "problems": problems, **counts}

    async def execute_pipeline_definition(
        self,
        pipeline_json: dict[str, Any],
        user_id: str | None,
        priority: JobPriority,
        project_id: str = DEFAULT_PROJECT,
        pipeline_id: str | None = None,
        rerun_of: str | None = None,
        deterministic: bool = False,
        origin: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a pipeline definition supplied by the API client; ``pipeline_id`` names the saved pipeline,
        ``rerun_of`` the run this one repeats. ``origin`` records what configured the run (pipeline revision, recipe
        binding, sweep trial; D22 §5); a recipe or sweep may also carry it in the document's ``origin`` key."""
        if not pipeline_json:
            return await self.execute_pipeline(user_id=user_id or "system", priority=priority)

        pipeline_json, recipe_binding = await self._with_recipes(pipeline_json, project_id)
        pipeline_json = await self._with_data_pipelines(pipeline_json, project_id)
        pipeline = self._pipeline_from_definition(pipeline_json)
        result = await self.orchestrator._execute_pipeline(
            pipeline, user_id=user_id, priority=priority, project_id=project_id, pipeline_id=pipeline_id,
            definition=pipeline_json, rerun_of=rerun_of, deterministic=deterministic,
            origin={
                **(pipeline_json.get("origin") or {}),
                **({"recipe": recipe_binding} if recipe_binding else {}),
                **{k: v for k, v in (origin or {}).items() if v is not None},
            },
        )
        return {
            "execution_id": str(result.get("execution_id")),
            "job_id": str(result.get("pipeline_id") or pipeline.id),
            "status": result.get("status", "started"),
            "message": "Pipeline execution started successfully",
            "progress": 0,
            "optimization": result.get("optimization"),
            "execution_plan": result.get("execution_plan"),
            "generated_code_path": result.get("generated_code_path"),
        }

    async def _with_recipes(
        self, pipeline_json: dict[str, Any], project_id: str
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """The document with every training step that names a recipe resolved against it (D22 §4.3), and the recipe
        binding to record on the run. A resolved step is rebuilt from its resolved config, so a job the Builder made
        for it beforehand is dropped. Every launcher (canvas, saved pipeline, automation, recipe, sweep) passes here."""
        nodes = pipeline_json.get("nodes") or []
        if not any(isinstance(n, dict) and (n.get("config") or {}).get("recipe") for n in nodes):
            return pipeline_json, None
        from backend.controllers.recipe_controller import get_recipe_controller

        recipes = get_recipe_controller()
        targets = {str(e.get("target")) for e in pipeline_json.get("edges") or [] if isinstance(e, dict)}
        binding: dict[str, Any] | None = None
        resolved_nodes = []
        for node in nodes:
            config = node.get("config") if isinstance(node, dict) else None
            if not isinstance(config, dict) or not config.get("recipe"):
                resolved_nodes.append(node)
                continue
            resolved, used = await asyncio.to_thread(
                recipes.resolve_stage, config, project_id, str(node.get("id")) in targets, str(node.get("type")),
                str(node.get("id") or ""),
            )
            binding = binding or used  # a run records one recipe binding: the first step that took one
            resolved_nodes.append({k: v for k, v in {**node, "config": resolved}.items() if k not in ("job_id", "jobId")})
        return {**pipeline_json, "nodes": resolved_nodes}, binding

    async def _with_data_pipelines(self, pipeline_json: dict[str, Any], project_id: str) -> dict[str, Any]:
        """The document with every data-pipeline step filled from the saved data pipeline it names (D22 §7.1): its
        latest revision and document go into the step's settings, so the run record holds the revision it built.
        A job the Builder made for the step is dropped; it is rebuilt from the resolved settings."""
        nodes = pipeline_json.get("nodes") or []
        if not any(isinstance(n, dict) and n.get("type") == "data_pipeline" for n in nodes):
            return pipeline_json
        from backend.dependencies.data_pipelines import get_data_pipeline_service

        service = get_data_pipeline_service()
        resolved_nodes = []
        for node in nodes:
            config = node.get("config") if isinstance(node, dict) else None
            if not isinstance(config, dict) or node.get("type") != "data_pipeline":
                resolved_nodes.append(node)
                continue
            if not config.get("pipeline_id"):
                raise ValueError(f"Step {node.get('name') or node.get('id')!r} needs a data pipeline")
            try:
                build = await service.build_config(
                    project_id, str(config["pipeline_id"]), int(config.get("revision") or 0)
                )
            except (DefinitionNotFoundError, DocumentError) as exc:
                raise ValueError(f"Step {node.get('name') or node.get('id')!r}: {exc}") from exc
            merged = {**config, **build.model_dump(exclude={"results"})}
            resolved_nodes.append({k: v for k, v in {**node, "config": merged}.items() if k not in ("job_id", "jobId")})
        return {**pipeline_json, "nodes": resolved_nodes}

    @staticmethod
    def _gate_of(node: dict[str, Any]) -> dict[str, str]:
        """The step's ``run_if`` (D22 §4.7), set on the step or in its settings, as node metadata."""
        gate = node.get("run_if") or (node.get("config") or {}).get("run_if")
        return {"run_if": str(gate).strip()} if gate and str(gate).strip() else {}

    @staticmethod
    def _compute_of(node: dict[str, Any], node_type: str) -> dict[str, Any]:
        """The step's compute requirements (D23 §8.1: pool, GPUs, node, environment, nodes), from its settings."""
        from backend.core.pipeline.compute.environments import environment_of
        from backend.core.pipeline.compute.nodes import BASE_ENVIRONMENT
        from backend.core.pipeline.engine.placement import ENVIRONMENT_KEY, NODES_KEY, compute_settings

        config = node.get("config") or {}
        found = compute_settings(config)
        try:
            nodes = int(config.get("num_nodes") or 1)
        except (TypeError, ValueError):
            nodes = 1  # the stage's own validation reports it
        if nodes > 1 and str(config.get("distributed_strategy") or "none") != "none":
            found[NODES_KEY] = nodes  # a multi-node step: one unit on each of that many nodes (D23 §8.4)
        environment = environment_of(node_type, node.get("config"))
        if environment != BASE_ENVIRONMENT:
            found[ENVIRONMENT_KEY] = environment
        return {"compute": found} if found else {}

    def _pipeline_from_definition(self, pipeline_json: dict[str, Any]) -> Pipeline:
        pipeline = Pipeline.from_dict({
            "name": pipeline_json.get("name", "Ad hoc Pipeline"),
            "description": pipeline_json.get("description", "Pipeline submitted from the UI"),
            "nodes": [
                {
                    "id": node["id"],
                    "name": node.get("name", node["id"]),
                    "type": self._frontend_node_type(node.get("type", "custom")),
                    "config": {"parameters": node.get("config", {})},
                    "metadata": {**node.get("metadata", {}), **self._gate_of(node), **self._compute_of(node, self._frontend_node_type(node.get("type", "custom")))},
                    "job": self._job_from_node(node),
                }
                for node in pipeline_json.get("nodes", [])
            ],
            "edges": pipeline_json.get("edges", []),
            "tags": pipeline_json.get("tags", []),
            "repeats": pipeline_json.get("repeats") or [],
        })
        validate_repeats(pipeline)  # before the run is recorded: a bad group is a bad request
        return pipeline

    def _frontend_node_type(self, stage_type: str) -> str:
        """Map UI stage identifiers to backend node types."""
        return node_type_for(stage_type, STAGE_NODE_TYPES)

    def _job_from_node(self, node: dict[str, Any]) -> BaseJob | None:
        if (node.get("metadata") or {}).get(REUSED_KEY):
            return None  # a step re-used from an earlier run does not run again (ISS-0256)
        job_id = node.get("job_id") or node.get("jobId")
        if not job_id:
            # A run started from a document (no job made by the stage's own route): make the same typed job (ISS-0191).
            return build_job(str(node.get("type") or ""), node.get("config"), str(node.get("name") or ""))
        try:
            return self._get_job(UUID(str(job_id)))
        except ValueError:
            logger.warning("Ignoring invalid pipeline node job_id: %s", job_id)
            return None
    async def get_execution_logs(
        self,
        execution_id: UUID,
        node_id: str | None = None,
        tail: int = 100
    ) -> dict[str, Any]:
        """
        Get logs for an execution
        
        Args:
            execution_id: Execution ID
            node_id: Optional node ID to filter logs
            tail: Number of lines to return from the end
        
        Returns:
            Logs
        """
        try:
            logs = await self.orchestrator.get_execution_logs(execution_id, node_id=node_id or "*")
            if not logs and not await self.orchestrator.knows_run(execution_id):
                return {"error": "Execution not found"}
            
            # Apply tail if logs is a list
            if isinstance(logs, list) and len(logs) > tail:
                logs = logs[-tail:]
            
            return {
                "execution_id": str(execution_id),
                "node_id": node_id,
                "logs": logs or [],  # None when nothing was logged yet (ISS-0602)
                "tail": tail
            }
        except Exception as e:
            logger.error(f"Failed to get execution logs: {e}", exc_info=True)
            return {"error": str(e)}
