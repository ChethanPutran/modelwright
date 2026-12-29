"""Create a sample project, or a new project from a pipeline template: the project, its generated dataset, a sized
Model Studio graph and a saved pipeline."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.model_studio.instantiate import instantiate as size_template
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.templates import get_template, missing_reason
from backend.core.features.samples.catalog import Sample, sample
from backend.core.features.samples.guides import guide
from backend.core.features.samples.starters import starter
from backend.core.features.workspace.store import DATA, TRAINING
from backend.core.pipeline.engine import templates
from backend.utils.artifact_refs import retarget_artifact_ref

logger = logging.getLogger(__name__)

NAME_ATTEMPTS = 20
COLUMN_GAP = 260


def _featurized(s: Sample, dataset: dict[str, Any], folder: Path) -> dict[str, Any]:
    """The table the pipeline's Featurize step will write, made now (the samples are small) to size the graph for it."""
    step = next(st for st in templates.instantiate(s.pipeline_template_id).stages if st.type == "featurize")
    known = {k: v for k, v in step.config.items() if k in FeaturizeConfig.model_fields and v is not None}
    config = FeaturizeConfig.model_validate(known)
    made = get_modality(config.modality).require("featurize")(dataset["path"], folder, config, None)
    return {"path": made["output_path"], "kind": "table"}


class Projects(Protocol):
    async def create_project(self, name: str, description: str | None, creator: str) -> dict[str, Any]: ...

    async def delete_project(self, project_id: str) -> None: ...


class Definitions(Protocol):
    async def create_definition(
        self, project_id: str, name: str, document: dict[str, Any], actor: dict[str, Any] | None, kind: str = TRAINING
    ) -> dict[str, Any]: ...


def _fill(value: Any, dataset: str | None, graph: str | None, more: dict[str, str] | None = None) -> Any:
    if value == "{dataset}":
        return dataset
    if value == "{graph}":
        return graph
    return (more or {}).get(value, value) if isinstance(value, str) else value


def pipeline_document(
    s: Sample, dataset_path: str | None, graph_id: str | None, more: dict[str, str] | None = None
) -> dict[str, Any]:
    """The saved-pipeline document: the template's steps in a chain, with the sample's settings."""
    steps = templates.get_template(s.pipeline_template_id).steps
    made = zip(templates.instantiate(s.pipeline_template_id).stages, steps, strict=True)
    stages = [(stage, step.key) for stage, step in made if stage.type not in s.skip]
    ids = {key: stage.id for stage, key in stages}
    nodes = []
    for i, (stage, key) in enumerate(stages):
        settings = {
            **stage.config,
            **{
                k: retarget_artifact_ref(_fill(v, dataset_path, graph_id, more), ids)
                for k, v in {**s.settings.get(stage.type, {}), **s.settings.get(key, {})}.items()
            },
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


def data_pipeline_document(s: Sample, dataset_id: str) -> dict[str, Any]:
    """The saved data pipeline: the sample's ``data_steps`` in a chain."""
    nodes = [
        {
            "id": f"step{i}",
            "step": step,
            "title": title,
            "settings": {k: dataset_id if v == "{dataset_id}" else v for k, v in settings.items()},
            "position": {"x": float(i * COLUMN_GAP), "y": 0.0},
        }
        for i, (step, title, settings) in enumerate(s.data_steps, 1)
    ]
    return {"nodes": nodes, "edges": [{"source": a["id"], "target": b["id"]} for a, b in pairwise(nodes)]}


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

    def _dataset(self, s: Sample, project_id: str) -> dict[str, Any] | None:
        if s.generate is None:
            return None
        filename, content = s.generate()
        writer = self.datasets.writer(filename, project_id)
        writer.write(content)
        return writer.finish()

    def _graph(self, s: Sample, dataset: dict[str, Any] | None, project_id: str, author: dict[str, str]) -> str | None:
        if s.graph_template is None or dataset is None:
            return None
        target = (s.settings.get("training") or {}).get("target_column")
        if s.size_on_features:
            with tempfile.TemporaryDirectory() as folder:
                return self._save_graph(s, _featurized(s, dataset, Path(folder)), project_id, author, target)
        return self._save_graph(s, dataset, project_id, author, target)

    def _more_graphs(self, s: Sample, project_id: str, creator: str, author: dict[str, Any]) -> dict[str, str]:
        """The graphs of ``more_graphs``, as their templates are; returns their ids by the name in braces."""
        made = {}
        by = {"id": str(author.get("user_id") or creator), "name": str(author.get("name") or "")}
        for name, template_id in s.more_graphs.items():
            template = get_template(template_id)
            if template is None:
                raise ValueError(missing_reason(template_id))
            package = ModelPackage.model_validate(template["package"])
            made[name] = str(self.graphs.create(package, project_id, by)["id"])
        return made

    def _save_graph(
        self, s: Sample, dataset: dict[str, Any], project_id: str, author: dict[str, str], target: str | None
    ) -> str:
        assert s.graph_template is not None
        if get_template(s.graph_template) is None:  # of a plugin that is not here
            raise ValueError(missing_reason(s.graph_template))
        sized = size_template(s.graph_template, dataset, s.task_id, s.num_classes, f"{s.id}-model", target=target)
        saved = self.graphs.create(ModelPackage.model_validate(sized["package"]), project_id, author)
        return str(saved["id"])

    @asynccontextmanager
    async def _removed_on_failure(self, s: Sample, project_id: str) -> AsyncIterator[None]:
        """If filling the project fails, delete it and what was made in it, so no half-made project is left."""
        try:
            yield
        except Exception:
            logger.exception("Filling project %s from %s failed; removing it", project_id, s.id)
            await asyncio.to_thread(self._discard, project_id)
            await self.projects.delete_project(project_id)
            raise

    async def _data_and_graph(
        self, s: Sample, project_id: str, creator: str, author: dict[str, Any]
    ) -> tuple[str | None, str | None]:
        """Create the dataset, the graph and the data pipeline of ``s``, where it has them; returns the dataset's path
        and the graph's id."""
        dataset = await asyncio.to_thread(self._dataset, s, project_id)
        graph_author = {"id": str(author.get("user_id") or creator), "name": str(author.get("name") or "")}
        graph_id = await asyncio.to_thread(self._graph, s, dataset, project_id, graph_author)
        if dataset and s.data_steps:
            document = data_pipeline_document(s, dataset["id"])
            await self.definitions.create_definition(project_id, f"{s.title}: clean", document, author, DATA)
        return (dataset["path"] if dataset else None), graph_id

    async def _contents(self, s: Sample, project_id: str, creator: str, author: dict[str, Any]) -> str:
        """Put the dataset, the graph and the saved pipeline of ``s`` in a new project; returns the pipeline's id.
        On failure the project is removed."""
        async with self._removed_on_failure(s, project_id):
            dataset_path, graph_id = await self._data_and_graph(s, project_id, creator, author)
            more = await asyncio.to_thread(self._more_graphs, s, project_id, creator, author)
            document = pipeline_document(s, dataset_path, graph_id, more)
            saved = await self.definitions.create_definition(project_id, s.title, document, author)
        logger.info("%s filled project %s (pipeline %s)", s.id, project_id, saved["id"])
        return str(saved["id"])

    def _discard(self, project_id: str) -> None:
        for dataset in self.datasets.list(project_id):
            self.datasets.delete(dataset["id"])
        for graph in self.graphs.list(project_id):
            self.graphs.delete(graph["id"])

    async def instantiate(self, sample_id: str, creator: str, author: dict[str, Any]) -> dict[str, Any]:
        """Create the sample project; returns SampleProjectCreated (``job_id`` null: the data is generated here)."""
        s = sample(sample_id)
        project = await self._project(s, creator)
        pipeline_id = await self._contents(s, project["id"], creator, author)
        return {
            "project": {**project, "role": "admin", "is_default": False, "stats": None},
            "pipeline_id": pipeline_id,
            "job_id": None,
        }

    def _graph_for_unimported(self, s: Sample, project_id: str, author: dict[str, str]) -> str | None:
        """The graph of a guide whose data the user imports later, sized from the file they will get."""
        if s.generate is None:
            return None
        filename, content = s.generate()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / filename
            path.write_bytes(content)
            return self._graph(s, {"path": str(path), "kind": "table"}, project_id, author)

    async def start_guided(self, guide_id: str, creator: str, author: dict[str, Any]) -> dict[str, Any]:
        """Create a guided project with its model graph, and its data unless the user imports it; returns
        GuidedProjectStarted. ``stages`` are the filled-in settings of the stages the user adds."""
        g = guide(guide_id)
        s = g.sample
        project = await self._project(s, creator)
        async with self._removed_on_failure(s, project["id"]):
            dataset_path = None
            if g.imports_data:
                graph_author = {"id": str(author.get("user_id") or creator), "name": str(author.get("name") or "")}
                graph_id = await asyncio.to_thread(self._graph_for_unimported, s, project["id"], graph_author)
            else:
                dataset_path, graph_id = await self._data_and_graph(s, project["id"], creator, author)
        logger.info("Guided project %s created project %s", s.id, project["id"])
        return {
            "guide_id": s.id,
            "project_id": project["id"],
            "graph_id": graph_id,
            "materials": g.materials(),
            "stages": {
                stage: {k: _fill(v, dataset_path, graph_id) for k, v in config.items()}
                for stage, config in s.settings.items()
            },
        }

    async def from_template(
        self, template_id: str, name: str, description: str | None, creator: str, author: dict[str, Any]
    ) -> dict[str, Any]:
        """Create a project from a pipeline template (``starters``); returns the project with its ``pipeline_id``."""
        s = starter(template_id)
        project = await self.projects.create_project(name, description, creator)
        return {**project, "pipeline_id": await self._contents(s, project["id"], creator, author)}
