"""What the sweep runner needs from the rest of the platform, as protocols: starting and watching pipeline
executions (``TrialLauncher``) and reading recipes (``RecipeSource``). The implementations over the orchestrator and
the recipe controller are wired in ``dependencies/training.py``; tests pass fakes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol


class TrialLauncher(Protocol):
    """Starts, watches and controls the pipeline execution of a trial."""

    async def start(self, pipeline_json: dict[str, Any], project_id: str, user_id: str | None) -> str:
        """Start the pipeline; returns the execution id."""
        ...

    async def snapshot(self, execution_id: str) -> dict[str, Any] | None:
        """The run as ``/pipelines/executions`` lists it (status, steps with ``metric_series``); None if unknown."""
        ...

    async def control(self, execution_id: str, action: str) -> None:
        """Pause, resume or stop the run (a finished run is left alone)."""
        ...


class RecipeSource(Protocol):
    """Reads a recipe and turns settings into its training pipeline."""

    def recipe(self, recipe_id: str, project_id: str) -> dict[str, Any]:
        """The stored recipe; raises ``RecipeNotFoundError``."""
        ...

    def recipe_at(self, recipe_id: str, project_id: str, revision: int) -> dict[str, Any]:
        """The recipe as it was at ``revision``; raises ``RecipeNotFoundError`` or ``RecipeError`` (a revision saved
        before revisions were kept in full cannot be read)."""
        ...

    def validate(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Settings checked against the training stage; raises ``RecipeError``."""
        ...

    def pipeline(self, recipe: dict[str, Any], settings: dict[str, Any], name: str) -> dict[str, Any]:
        """A training pipeline (no evaluation) of the recipe's bindings with ``settings``."""
        ...

    def setting_label(self, key: str) -> str | None:
        """The training catalog's label of a setting; None for an unknown key."""
        ...


class PipelineSource(Protocol):
    """Reads a saved pipeline and lays one trial over its training step (D22 §4.5)."""

    async def check(self, pipeline_id: str, project_id: str, recipe_id: str) -> int:
        """The pipeline's current revision; raises ``SweepError``-like ``ValueError`` when it is unknown or has no
        training step that names the recipe."""
        ...

    async def trial_pipeline(
        self, pipeline_id: str, revision: int, project_id: str, recipe: dict[str, Any], params: dict[str, Any], name: str
    ) -> dict[str, Any]:
        """The pipeline at ``revision`` as a runnable ``pipeline_json``: the step that names the recipe pins this recipe
        revision and carries ``params`` as overrides; every other step runs as saved."""
        ...


# Called once when a sweep ends by itself: (sweep, "completed" | "failed", one line about how it went). Stopping a sweep
# does not call it. The platform's implementation stores a notification for the person who started the sweep.
SweepNotify = Callable[[dict[str, Any], str, str], Awaitable[None]]
