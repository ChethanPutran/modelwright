"""The experiments' view of the platform (``core/features/experiments/ports.py``): datasets and model graphs of the
request's project, as the training stage will read them."""

from __future__ import annotations

from pathlib import Path

from backend.core.engines.datasets.store import DatasetError, DatasetStore
from backend.core.engines.model_studio.custom_components import CustomCodeDisabledError
from backend.core.engines.model_studio.store import GraphNotFoundError, ModelGraphStore
from backend.core.features.experiments.models import ExperimentError
from backend.core.features.experiments.ports import DatasetRef, GraphRef
from backend.core.features.stages.training import custom_library
from backend.core.pipeline.engine.artifact_resolver import (
    ArtifactResolutionError,
    check_input_path,
    check_input_project,
)
from backend.core.tenancy.projects import project_of

TASKS_A_DATASET_NAMES = ("classification", "regression")


class PlatformExperimentSource:
    def __init__(self, datasets: DatasetStore, graphs: ModelGraphStore) -> None:
        self.datasets = datasets
        self.graphs = graphs

    def dataset(self, reference: str, project_id: str) -> DatasetRef:
        if "/" in reference:
            return self._path(reference, project_id)
        try:
            meta = self.datasets.get(reference)
        except DatasetError as exc:
            raise ExperimentError(f"Unknown dataset {reference!r}") from exc
        if project_of(meta) != project_id:
            raise ExperimentError(f"Unknown dataset {reference!r}")
        named = meta.get("target") or {}
        target = {}
        if named.get("column"):
            target["target_column"] = named["column"]
        if named.get("task") in TASKS_A_DATASET_NAMES:
            target["graph_task"] = named["task"]
        return DatasetRef(str(meta["path"]), target)

    @staticmethod
    def _path(path: str, project_id: str) -> DatasetRef:
        try:
            check_input_path(path, "dataset")
            check_input_project(path, "dataset", project_id)
        except ArtifactResolutionError as exc:
            raise ExperimentError(str(exc)) from exc
        if not Path(path).exists():
            raise ExperimentError(f"There is no dataset at {path}")
        return DatasetRef(path)

    def graph(self, graph_id: str, revision: str | None, project_id: str) -> GraphRef:
        try:
            if self.graphs.project(graph_id) != project_id:
                raise ExperimentError(f"Unknown model graph {graph_id!r}")
            if revision:
                package = self.graphs.revision(graph_id, revision)
            else:
                saved = self.graphs.get(graph_id)
                package, revision = saved["package"], str(saved["revision"])
        except GraphNotFoundError as exc:
            what = f"revision {revision} of model graph {graph_id!r}" if revision else f"model graph {graph_id!r}"
            raise ExperimentError(f"Unknown {what}") from exc
        try:
            library = custom_library(package, project_id)
        except CustomCodeDisabledError as exc:
            raise ExperimentError(f"Model graph {graph_id!r} cannot be trained here: {exc}") from exc
        return GraphRef(revision, package, library)
