"""What the assistant reads from the rest of the platform, as a small read-only protocol
(``controllers/assistant_platform.py`` implements it over the orchestrator, the dataset store, the Model Studio graph
store and pipeline validation; tests pass a fake). Every method is scoped to the caller's project and none writes."""

from __future__ import annotations

from typing import Any, Protocol


class Platform(Protocol):
    async def runs(self, project_id: str, limit: int) -> list[dict[str, Any]]:
        """Recent runs of the project, newest first, as ``/pipelines/executions`` lists them (with ``steps``)."""
        ...

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        """Dataset metadata of the project, newest first."""
        ...

    async def dataset_facts(self, project_id: str, dataset_id: str) -> dict[str, Any] | None:
        """One dataset of the project: its metadata, item count and quality-check summaries; None when unknown."""
        ...

    async def graph(self, project_id: str, graph_id: str) -> dict[str, Any] | None:
        """A Model Studio graph of the project (name, nodes, edges); None when unknown or another project's."""
        ...

    async def validate(self, project_id: str, pipeline_json: dict[str, Any]) -> list[str]:
        """Problems of a pipeline definition in the project (POST /pipelines/validate); empty when it is valid."""
        ...
