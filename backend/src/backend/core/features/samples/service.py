"""Create a sample project: the project, its generated dataset, a sized Model Studio graph and a saved pipeline."""

from __future__ import annotations

import asyncio
import logging
from itertools import pairwise
from typing import Any, Protocol

from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.instantiate import instantiate as size_template
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.features.samples import guided
from backend.core.features.samples.catalog import Sample, sample
from backend.core.pipeline.engine import templates

logger = logging.getLogger(__name__)

NAME_ATTEMPTS = 20
COLUMN_GAP = 260


class Projects(Protocol):
    async def create_project(self, name: str, description: str | None, creator: str) -> dict[str, Any]: ...


class Definitions(Protocol):
    async def create_definition(
        self, project_id: str, name: str, document: dict[str, Any], actor: dict[str, Any] | None
    ) -> dict[str, Any]: ...


def _fill(value: Any, dataset: str, graph: str | None) -> Any:
    if value == "{dataset}":
        return dataset
    if value == "{graph}":
        return graph
    return value


def pipeline_document(s: Sample, dataset_path: str, graph_id: str | None) -> dict[str, Any]:
    """The saved-pipeline document: the template's steps in a chain, with the sample's settings."""
    stages = [st for st in templates.instantiate(s.pipeline_template_id).stages if st.type not in s.skip]
    nodes = []
    for i, stage in enumerate(stages):
        settings = {
            **stage.config,
            **{k: _fill(v, dataset_path, graph_id) for k, v in s.settings.get(stage.type, {}).items()},
        }
        nodes.append(
            {
                "id": stage.id,
                "type": stage.type,
                "name": stage.name,
                "settings": settings,
                "position": {"x": float(i * COLUMN_GAP), "y": 0.0},
            }
        )
    edges = [{"source": a["id"], "target": b["id"]} for a, b in pairwise(nodes)]
    return {"nodes": nodes, "edges": edges}


class SampleProjects:
    """Creates sample projects over the identity, dataset, graph and saved-pipeline stores."""

    def __init__(
        self, projects: Projects, datasets: DatasetStore, graphs: ModelGraphStore, definitions: Definitions
    ) -> None:
        self.projects = projects
        self.datasets = datasets
        self.graphs = graphs
        self.definitions = definitions

    async def _project(self, s: Sample, creator: str) -> dict[str, Any]:
        from backend.core.tenancy.identity.store import IdentityError

        base = f"{s.title} (sample)"
        for attempt in range(1, NAME_ATTEMPTS + 1):
            name = base if attempt == 1 else f"{base} {attempt}"
            try:
                return await self.projects.create_project(name, f"Sample project: {s.description}", creator)
            except IdentityError as exc:
                if "already exists" not in str(exc):
                    raise
        raise ValueError(f"There are already {NAME_ATTEMPTS} copies of the {s.title} sample; delete one first")

    def _dataset(self, s: Sample, project_id: str) -> dict[str, Any]:
        filename, content = s.generate()
        writer = self.datasets.writer(filename, project_id)
        writer.write(content)
        return writer.finish()

    def _graph(self, s: Sample, dataset: dict[str, Any], project_id: str, author: dict[str, str]) -> str | None:
        if s.graph_template is None:
            return None
        target = (s.settings.get("training") or {}).get("target_column")
        sized = size_template(s.graph_template, dataset, s.task_id, None, f"{s.id}-model", target=target)
        saved = self.graphs.create(ModelPackage.model_validate(sized["package"]), project_id, author)
        return str(saved["id"])

    async def instantiate(self, sample_id: str, creator: str, author: dict[str, Any]) -> dict[str, Any]:
        """Create the sample project; returns SampleProjectCreated (``job_id`` null: the data is generated here)."""
        s = sample(sample_id)
        project = await self._project(s, creator)
        dataset = await asyncio.to_thread(self._dataset, s, project["id"])
        graph_author = {"id": str(author.get("user_id") or creator), "name": str(author.get("name") or "")}
        graph_id = await asyncio.to_thread(self._graph, s, dataset, project["id"], graph_author)
        document = pipeline_document(s, dataset["path"], graph_id)
        saved = await self.definitions.create_definition(project["id"], s.title, document, author)
        logger.info(
            "Sample %s created project %s (dataset %s, pipeline %s)", s.id, project["id"], dataset["id"], saved["id"]
        )
        return {
            "project": {**project, "role": "admin", "is_default": False, "stats": None},
            "pipeline_id": saved["id"],
            "job_id": None,
        }

    async def start_guided(self, creator: str, author: dict[str, Any]) -> dict[str, Any]:
        """Create the guided project with its data and model graph only; returns GuidedProjectStarted. ``stages`` are
        the filled-in settings of the stages the user adds."""
        s = guided.SAMPLE
        project = await self._project(s, creator)
        dataset = await asyncio.to_thread(self._dataset, s, project["id"])
        graph_author = {"id": str(author.get("user_id") or creator), "name": str(author.get("name") or "")}
        graph_id = await asyncio.to_thread(self._graph, s, dataset, project["id"], graph_author)
        logger.info("Guided project %s created project %s", s.id, project["id"])
        return {
            "project_id": project["id"],
            "graph_id": graph_id,
            "stages": {
                stage: {k: _fill(v, dataset["path"], graph_id) for k, v in config.items()}
                for stage, config in s.settings.items()
            },
        }
