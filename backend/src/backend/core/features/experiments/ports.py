"""What experiments need from the rest of the platform: the dataset and the model graphs of a project
(``ExperimentSource``, implemented in ``controllers/experiment_adapters.py``). Runs are started and watched through the
sweeps' ``TrialLauncher``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from backend.core.engines.model_studio.components import Component


@dataclass(frozen=True)
class DatasetRef:
    path: str
    target: dict[str, Any] = field(default_factory=dict)  # settings the dataset names itself: target_column, graph_task


@dataclass(frozen=True)
class GraphRef:
    revision: str
    package: dict[str, Any]
    library: list[Component] = field(default_factory=list)  # the project's custom components the graph uses


class ExperimentSource(Protocol):
    """Reads what an experiment trains; every method raises ``ExperimentError`` when the project does not have it."""

    def dataset(self, reference: str, project_id: str) -> DatasetRef:
        """A dataset by id, or a path the server may read."""
        ...

    def graph(self, graph_id: str, revision: str | None, project_id: str) -> GraphRef:
        """A model graph at ``revision`` (None = its latest), checked to be trainable on this server."""
        ...
