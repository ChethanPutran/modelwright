"""``Client``: pipelines, runs, datasets, models, deployments, model graphs and experiments over the Modelwright REST API (httpx)."""

from __future__ import annotations

import builtins
import os
import time
from typing import Any
from urllib.parse import quote

import httpx

from modelwright.area import Area
from modelwright.pipeline import Pipeline
from modelwright.studio import CustomComponents, Experiments, Graphs, Studio

DEFAULT_URL = "http://localhost:8000/api/v1"
TOKEN_ENV = "MW_TOKEN"
TIMEOUT_SECONDS = 30.0
POLL_SECONDS = 2.0
FINISHED = {"completed", "failed", "cancelled", "stopped", "interrupted"}


class ModelwrightError(RuntimeError):
    """The API refused or failed a request; ``status_code`` and the server's ``detail`` are kept."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class Client:
    """Connect with ``Client(base_url, token, project_id)``; each defaults to ``MW_URL``, ``MW_TOKEN`` and ``MW_PROJECT``.

    Pass ``http`` (an ``httpx.Client``) to reuse a connection or to test against an in-process app.
    """

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        project_id: str | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("MW_URL") or DEFAULT_URL).rstrip("/")
        headers = {}
        if token := token or os.environ.get(TOKEN_ENV):
            headers["Authorization"] = f"Bearer {token}"
        if project := project_id or os.environ.get("MW_PROJECT"):
            headers["X-Project-Id"] = project
        self._http = http or httpx.Client(timeout=TIMEOUT_SECONDS)
        self._headers = headers
        self.pipelines = Pipelines(self)
        self.runs = Runs(self)
        self.datasets = Datasets(self)
        self.models = Models(self)
        self.deployments = Deployments(self)
        self.studio = Studio(self)
        self.graphs = Graphs(self)
        self.custom_components = CustomComponents(self)
        self.experiments = Experiments(self)

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        """One call; the JSON answer, or ``ModelwrightError`` carrying the server's message."""
        response = self._http.request(method, self.base_url + path, headers=self._headers, **kwargs)
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ModelwrightError(response.status_code, str(detail))
        return response.json() if response.content else None

    def close(self) -> None:
        self._http.close()


class Pipelines(Area):
    """Saved pipelines and starting runs."""

    def list(self) -> list[dict[str, Any]]:
        return list(self._client.request("GET", "/pipelines/definitions"))

    def save(self, pipeline: Pipeline) -> dict[str, Any]:
        """Save (create) the pipeline in the project; returns the saved definition."""
        body = {"name": pipeline.name, "document": pipeline.document()}
        return dict(self._client.request("POST", "/pipelines/definitions", json=body))

    def matches(self, name_or_id: str) -> builtins.list[dict[str, Any]]:
        """Every saved pipeline with this id or name, most recently edited first (names need not be unique)."""
        return [p for p in self.list() if name_or_id in (p.get("id"), p.get("name"))]

    def find(self, name_or_id: str) -> dict[str, Any]:
        """A saved pipeline by id or name; the newest when several share a name."""
        matches = self.matches(name_or_id)
        if not matches:
            raise ModelwrightError(404, f"No saved pipeline {name_or_id!r}")
        return matches[0]

    def run(self, pipeline: Pipeline | str) -> dict[str, Any]:
        """Start a run: a ``Pipeline`` as described, or a saved pipeline by name or id. Returns the execution."""
        if not isinstance(pipeline, Pipeline):
            return self.run_saved(self.find(pipeline)["id"])
        return dict(self._client.request("POST", "/pipelines/execute", json=pipeline.run_request()))

    def run_saved(self, pipeline_id: str) -> dict[str, Any]:
        """Start a run of the saved pipeline with this id (no lookup by name). Returns the execution."""
        body = {"config": {}, "pipeline_id": pipeline_id}
        return dict(self._client.request("POST", "/pipelines/execute", json=body))

    def code(self, name_or_id: str, fmt: str = "python") -> str:
        """The saved pipeline as ``yaml`` or ``python`` (SDK) code."""
        found = self.find(name_or_id)
        return str(
            self._client.request("GET", f"/pipelines/definitions/{found['id']}/code", params={"format": fmt})["text"]
        )


class Runs(Area):
    """Pipeline runs."""

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(self._client.request("GET", "/pipelines/executions", params={"limit": limit})["executions"])

    def get(self, execution_id: str) -> dict[str, Any]:
        return dict(self._client.request("GET", f"/pipelines/executions/{execution_id}/status"))

    def detail(self, execution_id: str) -> dict[str, Any]:
        """The run with the state of each step, also after it left the server's memory."""
        return dict(self._client.request("GET", f"/pipelines/executions/{execution_id}"))

    def failure(self, execution_id: str) -> dict[str, Any]:
        """Why the run's first failed step failed: the error, likely cause, last log lines and suggested fixes."""
        return dict(self._client.request("GET", f"/pipelines/executions/{execution_id}/failure"))

    def metrics(self, execution_id: str) -> dict[str, Any]:
        """The run's chart points: ``{node_id: {metric: [[step, value], ...]}}``."""
        return dict(self._client.request("GET", f"/pipelines/executions/{execution_id}/metrics")["metrics"])

    def logs(self, execution_id: str, tail: int = 100, node_id: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"tail": tail}
        if node_id:
            params["node_id"] = node_id
        return dict(self._client.request("GET", f"/pipelines/executions/{execution_id}/logs", params=params))

    def control(self, execution_id: str, action: str) -> Any:
        """``pause``, ``resume`` or ``stop`` a run."""
        return self._client.request("POST", f"/pipelines/executions/{execution_id}/{action}")

    def wait(
        self, execution_id: str, poll_seconds: float = POLL_SECONDS, timeout: float | None = None
    ) -> dict[str, Any]:
        """Poll until the run ends; raises ``TimeoutError`` after ``timeout`` seconds."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            status = self.get(execution_id)
            if str(status.get("status")) in FINISHED:
                return status
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"Run {execution_id} is still {status.get('status')} after {timeout} s")
            time.sleep(poll_seconds)


class Datasets(Area):
    def list(self) -> list[dict[str, Any]]:
        return list(self._client.request("GET", "/datasets"))

    def get(self, dataset_id: str) -> dict[str, Any]:
        return dict(self._client.request("GET", f"/datasets/{dataset_id}"))


class Models(Area):
    def list(self) -> list[dict[str, Any]]:
        return list(self._client.request("GET", "/models"))

    def get(self, name: str) -> dict[str, Any]:
        return dict(self._client.request("GET", f"/models/{quote(name, safe='')}"))


class Deployments(Area):
    def list(self) -> list[dict[str, Any]]:
        return list(self._client.request("GET", "/deployment/deployments"))

    def get(self, deployment_id: str) -> dict[str, Any]:
        return dict(self._client.request("GET", f"/deployment/deployments/{deployment_id}"))
