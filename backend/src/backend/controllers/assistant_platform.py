"""The platform as the assistant sees it (``core/features/assistant/platform.Platform``), read-only and per project:
runs from the orchestrator, datasets from the upload store, model graphs from the Model Studio store, and the same
pipeline validation as POST /pipelines/validate."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from backend.controllers.pipeline_controller import PipelineController, problem_text
from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.store import GraphNotFoundError, ModelGraphStore
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)


def _graph_view(graph: dict[str, Any]) -> dict[str, Any]:
    package = graph.get("package") or {}
    nodes, edges = [], []
    for name, definition in (package.get("definitions") or {}).items():
        for node in definition.get("nodes") or []:
            nodes.append(
                {
                    "definition": name,
                    "id": node.get("id"),
                    "op": node.get("op"),
                    "label": node.get("label"),
                    "params": node.get("params") or {},
                }
            )
        edges += [{"definition": name, "src": e.get("src"), "dst": e.get("dst")} for e in definition.get("edges") or []]
    return {"id": graph.get("id"), "name": graph.get("name"), "nodes": nodes, "edges": edges}


class AssistantPlatform:
    """Implements ``Platform`` over the running server's stores; nothing here writes."""

    def __init__(self, orchestrator: PipelineOrchestrator, datasets: DatasetStore, graphs: ModelGraphStore) -> None:
        self.orchestrator = orchestrator
        self.dataset_store = datasets
        self.graphs = graphs

    async def runs(self, project_id: str, limit: int) -> list[dict[str, Any]]:
        return await self.orchestrator.list_executions_with_history(limit, project_id)

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.dataset_store.list, project_id)

    async def dataset_facts(self, project_id: str, dataset_id: str) -> dict[str, Any] | None:
        meta = next((m for m in await self.datasets(project_id) if m.get("id") == dataset_id), None)
        if meta is None:
            return None
        count = await asyncio.to_thread(explorer.item_count, meta)
        checks = await asyncio.to_thread(explorer.quality_checks, meta)
        return {
            "meta": meta,
            "item_count": count,
            "quality_problems": [c["summary"] for c in checks if c["status"] != "good"],
        }

    async def graph(self, project_id: str, graph_id: str) -> dict[str, Any] | None:
        try:
            if await asyncio.to_thread(self.graphs.project, graph_id) != project_id:
                return None
            return _graph_view(await asyncio.to_thread(self.graphs.get, graph_id))
        except GraphNotFoundError:
            return None

    async def validate(self, project_id: str, pipeline_json: dict[str, Any]) -> list[str]:
        try:
            result = await PipelineController(self.orchestrator).validate_pipeline(pipeline_json, project_id)
        except (KeyError, TypeError) as exc:  # a document too malformed to read
            return [str(exc)]
        return [problem_text(p) for p in result["problems"]]
