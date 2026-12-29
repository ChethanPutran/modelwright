"""Route dependencies of the training screens: sweeps, experiments, checkpoint retention and promotion, step resources.

The sweep and experiment services are one per process (they own the runner tasks); each is rebuilt when the run-store database changes
(tests point ``RUN_STORE_URL`` at a temporary database).
"""

from __future__ import annotations

from typing import Any

from backend.controllers.experiment_adapters import PlatformExperimentSource
from backend.controllers.recipe_controller import get_recipe_controller
from backend.controllers.sweep_adapters import (
    OrchestratorTrialLauncher,
    RecipeControllerSource,
    WorkspacePipelineSource,
)
from backend.core.features.checkpoints.service import CheckpointService
from backend.core.features.checkpoints.store import get_project_settings_store
from backend.core.features.experiments import ExperimentService, get_experiment_store
from backend.core.features.sweeps import SweepService, get_sweep_store
from backend.core.pipeline.step_resources import StepResourceStore, get_step_resource_store

_sweeps: SweepService | None = None
_experiments: ExperimentService | None = None


async def notify_sweep_ended(sweep: dict[str, Any], outcome: str, text: str) -> None:
    """A sweep ended by itself: tell the person who started it (ISS-0293)."""
    from backend.core.features.collaboration import events
    from backend.core.features.collaboration.store import get_collaboration_store

    await events.deliver(
        get_collaboration_store(),
        sweep["project_id"],
        [sweep["created_by_id"]],
        events.sweep_ended(sweep, outcome == "failed", text),
    )


def get_sweep_service() -> SweepService:
    """The process's sweep service over the orchestrator and the recipe store."""
    global _sweeps
    from backend.dependencies.controller import get_orchestrator

    store = get_sweep_store()
    if _sweeps is None or _sweeps.store is not store:
        _sweeps = SweepService(
            store,
            OrchestratorTrialLauncher(get_orchestrator()),
            RecipeControllerSource(get_recipe_controller()),
            notify=notify_sweep_ended,
            pipelines=WorkspacePipelineSource(),
        )
    return _sweeps


async def shutdown_sweep_service() -> None:
    """Cancel the sweep runners (shutdown); the sweeps resume on the next start."""
    global _sweeps
    if _sweeps is not None:
        await _sweeps.shutdown()
    _sweeps = None


def get_experiment_service() -> ExperimentService:
    """The process's experiment service over the orchestrator, the datasets and the model graphs."""
    global _experiments
    from backend.api.routes.datasets import get_dataset_controller
    from backend.api.routes.model_studio import get_model_studio_controller
    from backend.dependencies.controller import get_orchestrator

    store = get_experiment_store()
    if _experiments is None or _experiments.store is not store:
        _experiments = ExperimentService(
            store,
            OrchestratorTrialLauncher(get_orchestrator()),
            PlatformExperimentSource(get_dataset_controller().store, get_model_studio_controller().store),
        )
    return _experiments


async def shutdown_experiment_service() -> None:
    """Cancel the experiment runners (shutdown); the experiments resume on the next start."""
    global _experiments
    if _experiments is not None:
        await _experiments.shutdown()
    _experiments = None


def get_checkpoint_service() -> CheckpointService:
    return CheckpointService(get_project_settings_store())


def get_resource_store() -> StepResourceStore:
    return get_step_resource_store()
