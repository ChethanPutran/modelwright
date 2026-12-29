"""The lineage strip of an object's page: the datasets, model graph, runs, models and deployments it is connected to, in
that order, each with the name and id its own page uses. It is a summary of the run lineage (``RunStore.lineage``): what
the object was made from and what was made from it, without the files in between (tokenizers, processed copies, reports).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from backend.api.schemas.pipelines import LineageStrip, LineageStripItem, LineageStripStage, StripKind
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.features.registry.model_files import DEPLOYMENT_STEP, model_uri_of
from backend.core.features.registry.store import RegistryStore
from backend.core.pipeline.engine.run_store import RunStore, artifact_label, step_lineage

ITEMS_SHOWN = 3  # a stage lists this many objects and counts the rest
STAGES: tuple[tuple[StripKind, str], ...] = (
    ("data", "Data"),
    ("graph", "Model graph"),
    ("run", "Run"),
    ("model", "Model"),
    ("deployment", "Deployment"),
)
DEPTH = 20


class StripTargetNotFoundError(LookupError):
    """The run or deployment is not in the project's history."""


class _Connected:
    """The artifacts and edges around the object, collected from one or more lineage walks."""

    def __init__(self) -> None:
        self.kinds: dict[str, str] = {}
        self.edges: list[dict[str, Any]] = []
        self.served: set[str] = set()  # models whose deployments belong on the strip

    def add(self, graph: dict[str, Any], downstream: bool = False) -> None:
        for node in graph["nodes"]:
            known = self.kinds.get(node["uri"], "unknown")
            if known == "unknown" or (known == "data" and node["kind"] == "model"):
                self.kinds[node["uri"]] = node["kind"]
        self.edges.extend(graph["edges"])
        if downstream:
            self.served.update(n["uri"] for n in graph["nodes"])


async def _around_uri(run_store: RunStore, project_id: str, uri: str) -> _Connected:
    found = _Connected()
    found.add(await run_store.lineage(uri, project_id, "up", DEPTH))
    found.add(await run_store.lineage(uri, project_id, "down", DEPTH), downstream=True)
    return found


async def _around_run(run_store: RunStore, project_id: str, run: dict[str, Any]) -> _Connected:
    found = _Connected()
    about = {k: run.get(k) for k in ("execution_id", "run_number", "pipeline_name", "started_at")}
    for step in run.get("steps") or []:
        if step.get("status") != "completed":
            continue
        for src_kind, src, dst_kind, dst, _relation in step_lineage(step):
            nodes = [{"uri": src, "kind": src_kind}, {"uri": dst, "kind": dst_kind}]
            found.add({"nodes": nodes, "edges": [{"src": src, "dst": dst, **about}]})
    made = {e["dst"] for e in found.edges}
    read = {e["src"] for e in found.edges} - made
    for uri in sorted(read):
        found.add(await run_store.lineage(uri, project_id, "up", DEPTH))
    for uri in sorted(made):
        if found.kinds[uri] in ("model", "data"):
            found.add(await run_store.lineage(uri, project_id, "down", DEPTH), downstream=True)
    return found


async def lineage_strip(
    project_id: str,
    run_store: RunStore,
    registry: RegistryStore,
    datasets: DatasetStore,
    graphs: ModelGraphStore,
    *,
    uri: str | None = None,
    execution_id: str | None = None,
    deployment_id: str | None = None,
) -> LineageStrip:
    """The strip of one object, named by exactly one of ``uri`` (a dataset or model), a run or a deployment."""
    deployments = await run_store.steps([DEPLOYMENT_STEP], project_id, include_removed=False)
    run: dict[str, Any] | None = None
    if execution_id:
        run = await run_store.get(execution_id)
        if run is None or run.get("project_id") != project_id:
            raise StripTargetNotFoundError(f"Execution {execution_id} not found")
        found = await _around_run(run_store, project_id, run)
    elif deployment_id:
        step = next((d for d in deployments if d.get("job_id") == deployment_id), None)
        if step is None:
            raise StripTargetNotFoundError(f"Deployment {deployment_id} not found")
        found = _Connected()
        model = model_uri_of(step)
        found.add(await run_store.lineage(model, project_id, "up", DEPTH))
        found.kinds[model] = "model"
    else:
        found = await _around_uri(run_store, project_id, str(uri))

    dataset_list = await asyncio.to_thread(datasets.list, project_id)
    graph_names = {g["id"]: str(g["name"]) for g in await asyncio.to_thread(graphs.list, project_id)}
    versions = [v for m in await registry.list_models(project_id) for v in m["versions"]]
    if uri and any(v["model_uri"] == uri for v in versions):
        found.kinds[uri] = "model"  # a model that was imported has no edges to say so

    by_stage: dict[StripKind, list[LineageStripItem]] = {
        "data": _data(found, dataset_list, uri),
        "graph": _graphs(found, graph_names),
        "run": _runs(found, run),
        "model": _models(found, versions, uri),
        "deployment": [
            LineageStripItem(
                label=f"dep-{str(d['job_id'])[:4]}",
                detail=f"run #{d['run_number']}" if d.get("run_number") else None,
                id=str(d["job_id"]),
                current=d["job_id"] == deployment_id,
            )
            for d in deployments
            if d.get("status") == "completed"
            and d.get("job_id")
            and (
                d["job_id"] == deployment_id
                if deployment_id
                else model_uri_of(d) in found.served or (run is not None and d["execution_id"] == execution_id)
            )
        ],
    }
    stages = []
    for kind, label in STAGES:
        items = sorted(by_stage[kind], key=lambda i: not i.current)  # stable: the newest first after the current one
        if items:
            shown = items[:ITEMS_SHOWN]
            stages.append(LineageStripStage(kind=kind, label=label, items=shown, more=len(items) - len(shown)))
    return LineageStrip(stages=stages)


def _newest_first(found: _Connected) -> list[dict[str, Any]]:
    return sorted(found.edges, key=lambda e: str(e.get("started_at") or ""), reverse=True)


def _data(found: _Connected, datasets: list[dict[str, Any]], uri: str | None) -> list[LineageStripItem]:
    """The project's datasets, and data no run here made; a processed copy in between is left out."""
    folders = {Path(str(d["path"])).resolve(): d for d in datasets if d.get("path")}
    made = {e["dst"] for e in found.edges}
    items: dict[str, LineageStripItem] = {}
    for path, kind in found.kinds.items():
        if kind not in ("data", "unknown"):
            continue
        place = Path(path).resolve()
        dataset = next((folders[p] for p in (place, *place.parents) if p in folders), None)
        if dataset is None and (kind == "unknown" or (path in made and path != uri)):
            continue
        key = str(dataset["id"]) if dataset else path
        items[key] = LineageStripItem(
            label=str(dataset.get("title") or dataset["name"]) if dataset else artifact_label(path),
            detail=dataset.get("version") if dataset else None,
            id=key if dataset else None,
            uri=path,
            current=path == uri or (key in items and items[key].current),
        )
    return list(items.values())


def _graphs(found: _Connected, names: dict[str, str]) -> list[LineageStripItem]:
    """Each model graph once: the lineage names it by id, by revision and as ``graph:<id>``."""
    ids = {
        uri.removeprefix("graph:").split("@", 1)[0]: None
        for uri, kind in found.kinds.items()
        if kind in ("graph", "model_graph")
    }
    return [LineageStripItem(label=names.get(i, i), id=i if i in names else None) for i in ids]


def _runs(found: _Connected, run: dict[str, Any] | None) -> list[LineageStripItem]:
    """The runs that made a model or data on the strip, and the run itself; one that only evaluated is left out."""
    current = str(run["execution_id"]) if run else None
    made_by = [e for e in _newest_first(found) if found.kinds.get(e["dst"]) in ("model", "data")]
    items: dict[str, LineageStripItem] = {}
    for entry in [*([run] if run else []), *made_by]:
        key = str(entry["execution_id"])
        number = entry.get("run_number")
        items.setdefault(
            key,
            LineageStripItem(
                label=f"Run #{number}" if number else "Run",
                detail=entry.get("pipeline_name") or None,
                id=key,
                current=key == current,
            ),
        )
    return list(items.values())


def _models(found: _Connected, versions: list[dict[str, Any]], uri: str | None) -> list[LineageStripItem]:
    """Registered models by name and version first, then the others by the run that made them."""
    registered: dict[str, dict[str, Any]] = {}
    for version in sorted(versions, key=lambda v: (v["stage"] != "production", str(v["created_at"]))):
        registered.setdefault(version["model_uri"], version)
    maker = {e["dst"]: e for e in reversed(_newest_first(found)) if e.get("run_number")}
    order = [*dict.fromkeys(e["dst"] for e in _newest_first(found)), *found.kinds]
    named: list[LineageStripItem] = []
    others: list[LineageStripItem] = []
    for path in dict.fromkeys(order):
        if found.kinds.get(path) != "model":
            continue
        entry = registered.get(path)
        number = (maker.get(path) or {}).get("run_number")
        item = LineageStripItem(
            label=f"{entry['model_name']} v{entry['version']}"
            if entry
            else f"From run #{number}"
            if number
            else artifact_label(path),
            detail=entry["stage"] if entry else "not registered",
            id=entry["model_name"] if entry else None,
            version=entry["version"] if entry else None,
            uri=path,
            current=path == uri,
        )
        (named if entry else others).append(item)
    return [*named, *others]
