"""Model Studio areas of the client: the component catalog, model graphs, custom components and experiments.

A ``package`` is a model graph document (MGIR), as ``templates()`` and ``graphs.get()`` return it.
"""

from __future__ import annotations

from typing import Any

from modelwright.area import Area


class Studio(Area):
    """The catalog and checks behind the graph editor."""

    def capabilities(self) -> dict[str, Any]:
        """Version, training programs, catalog version, whether custom code can run, and the devices."""
        return dict(self._get("/model-studio/capabilities"))

    def components(self) -> dict[str, Any]:
        """The component catalog of the project, custom components included."""
        return dict(self._get("/model-studio/components"))

    def templates(
        self, modality: str | None = None, task_id: str | None = None, dataset_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Starter graphs, ranked for a modality, task or dataset when given."""
        return list(self._get("/model-studio/templates", modality=modality, task_id=task_id, dataset_id=dataset_id))

    def validate(
        self, package: dict[str, Any], dry_run: bool = False, target: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Check a graph; ``dry_run`` also builds it and runs one forward pass."""
        body = {"package": package, "dry_run": dry_run, "target": target}
        return dict(self._client.request("POST", "/model-studio/validate", json=body))


class Graphs(Area):
    """Saved model graphs and their revisions."""

    def list(self) -> list[dict[str, Any]]:
        return [*self._get("/model-graphs")]

    def create(self, package: dict[str, Any]) -> dict[str, Any]:
        return dict(self._client.request("POST", "/model-graphs", json={"package": package}))

    def get(self, graph_id: str) -> dict[str, Any]:
        """The graph with its working copy in ``package``."""
        return dict(self._get(f"/model-graphs/{graph_id}"))

    def save(self, graph_id: str, package: dict[str, Any], base_revision: str | None = None) -> dict[str, Any]:
        """Save a new revision; with ``base_revision``, refused (409) when someone saved the graph since."""
        body = {"package": package, "base_revision": base_revision}
        return dict(self._client.request("PUT", f"/model-graphs/{graph_id}", json=body))

    def revisions(self, graph_id: str) -> Any:
        return self._get(f"/model-graphs/{graph_id}/revisions")

    def revision(self, graph_id: str, revision: str) -> dict[str, Any]:
        """The package as it was at ``revision``."""
        return dict(self._get(f"/model-graphs/{graph_id}/revisions/{revision}"))

    def diff(
        self, graph_id: str, base: str | None = None, head: str | None = None, other_graph: str | None = None
    ) -> dict[str, Any]:
        """Changes from ``base`` to ``head`` (default: the working copy), or from this graph to ``other_graph``."""
        return dict(self._get(f"/model-graphs/{graph_id}/diff", base=base, head=head, other_graph=other_graph))

    def runs(self, graph_id: str, revision: str | None = None) -> Any:
        """Runs that trained this graph, newest first."""
        return self._get(f"/model-graphs/{graph_id}/runs", revision=revision)


class CustomComponents(Area):
    """The project's own components: write, test, then register to use them in graphs."""

    PATH = "/model-studio/custom-components"

    def list(self) -> list[dict[str, Any]]:
        return [*self._get(self.PATH)]

    def create(self, component: dict[str, Any]) -> dict[str, Any]:
        """``component`` has name, category, ports, params, init_source, forward_source and shape_rule."""
        return dict(self._client.request("POST", self.PATH, json=component))

    def test(
        self,
        component_id: str,
        input_shapes: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the component once on random input, where the server allows custom code."""
        body = {"input_shapes": input_shapes, "params": params}
        return dict(self._client.request("POST", f"{self.PATH}/{component_id}/test", json=body))

    def register(self, component_id: str) -> dict[str, Any]:
        """Make a tested component available in the project's graphs."""
        return dict(self._client.request("POST", f"{self.PATH}/{component_id}/register"))


class Experiments(Area):
    """Several model graphs trained with the same data, settings and seeds."""

    def list(self, limit: int = 50, cursor: str | None = None) -> dict[str, Any]:
        """One page: ``items`` and the ``next_cursor`` to pass for the next."""
        return dict(self._get("/experiments", limit=limit, cursor=cursor))

    def create(
        self, name: str, dataset: str, arms: list[dict[str, Any]], seeds: list[int], **settings: Any
    ) -> dict[str, Any]:
        """Start one run per arm and seed. ``settings`` are the request's other fields (data_seed, base_settings,
        metric, baseline). An arm is ``{"label": ..., "model_graph": <graph id>, "settings": {...}}``."""
        body = {"name": name, "dataset": dataset, "arms": arms, "seeds": seeds, **settings}
        return dict(self._client.request("POST", "/experiments", json=body))

    def get(self, experiment_id: str) -> dict[str, Any]:
        """The runs, each arm's mean and interval, and its difference to the baseline."""
        return dict(self._get(f"/experiments/{experiment_id}"))

    def control(self, experiment_id: str, action: str) -> dict[str, Any]:
        """``pause``, ``resume`` or ``stop`` the whole experiment."""
        return dict(self._client.request("POST", f"/experiments/{experiment_id}/{action}"))
