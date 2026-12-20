"""What automations need from the rest of the platform, as a small protocol (``controllers/automation_platform.py``
implements it over the run store, saved pipelines, datasets and the model registry; tests pass a fake)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol


class Platform(Protocol):
    async def runs(self, project_id: str) -> list[dict[str, Any]]:
        """Recent runs, newest first: execution_id, pipeline_id, status, ended_at, run_number, error."""
        ...

    async def run(self, execution_id: str) -> dict[str, Any] | None:
        """One run (same fields), or None."""
        ...

    async def drift(self, project_id: str, deployment_id: str, since: datetime) -> list[dict[str, Any]]:
        """Drift measurements of one of the project's deployments since ``since`` (status, score, input, at);
        raises ``LookupError`` for a deployment of another project or one that does not exist."""
        ...

    async def model_status(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        """Whether the model a deployment serves still matches its inputs: ``{status, changes}`` as
        ``GET /pipelines/lineage/status`` answers (``current``, ``stale``, ``invalid`` or ``unknown``); raises
        ``LookupError`` for a deployment of another project or one that does not exist."""
        ...

    async def pipelines(self, project_id: str) -> dict[str, str]:
        """Saved pipeline id -> name."""
        ...

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        """Dataset metadata with ``version``, newest first."""
        ...

    async def item_count(self, meta: dict[str, Any]) -> int | None:
        """Rows or files of a dataset version, when countable."""
        ...

    async def quality_problems(self, meta: dict[str, Any]) -> list[str]:
        """Summaries of the dataset's quality checks that found something (empty: all pass)."""
        ...

    async def start_pipeline(self, project_id: str, pipeline_id: str, run_as: str) -> str:
        """Start a run of a saved pipeline; returns its execution id."""
        ...

    async def promote_if_better(
        self, project_id: str, execution_id: str, model_name: str, metric: str
    ) -> tuple[str, str]:
        """Register the run's model and promote it when not worse than production: (result, text)."""
        ...
