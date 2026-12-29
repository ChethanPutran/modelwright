"""Model Studio: component catalog, validation, code generation, dry-run and graph storage."""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

from pydantic_core import to_jsonable_python

from backend.controllers.workspace_controller import WorkspaceController
from backend.core.engines.model_studio import custom_components as custom
from backend.core.engines.model_studio.codegen import CodegenError, generate
from backend.core.engines.model_studio.comments import node_labels
from backend.core.engines.model_studio.components import Component, catalog, scoped_components
from backend.core.engines.model_studio.config import MGIR_VERSION, MODEL_STUDIO, GraphTarget
from backend.core.engines.model_studio.custom_lowering import (
    check_graph_execution,
    custom_ops,
    lower_registered,
    manifest,
)
from backend.core.engines.model_studio.custom_sandbox import CustomCodeSandboxError
from backend.core.engines.model_studio.diff import diff_packages
from backend.core.engines.model_studio.dryrun import dry_run, dry_run_isolated
from backend.core.engines.model_studio.export import export_project
from backend.core.engines.model_studio.graph_runs import TRAINING_STEP_TYPE, graph_runs
from backend.core.engines.model_studio.inspector import (
    InspectionError,
    InspectionStore,
    attention_map,
    run_inspection,
)
from backend.core.engines.model_studio.live import LiveHub, RedisBus
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.targets import check_target
from backend.core.engines.model_studio.templates import TemplateChoice, get_template, listed, ranked
from backend.core.engines.model_studio.validator import NodeCache, analyze, downstream_nodes, report
from backend.core.features.collaboration import graph_threads
from backend.core.features.collaboration import service as collaboration
from backend.core.features.collaboration.store import CommentNotFoundError, get_collaboration_store
from backend.core.features.workspace.people import initials
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.identity.store import Principal
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

MAX_VALIDATION_CACHES = 64  # editing sessions whose incremental-validation cache is kept (least recently used leaves)
WORKING_COPY = "working"  # the GraphDiff head that means the saved working copy


class ModelStudioController:
    def __init__(self, store: ModelGraphStore | None = None) -> None:
        self.store = store or ModelGraphStore(settings.MODEL_STORAGE_PATH / "graphs")
        self._live: LiveHub | None = None
        self.custom_store = custom.CustomComponentStore(settings.MODEL_STORAGE_PATH / "components")
        self.dataset_store: Any = None  # the uploads store, made on first use (its constructor creates the folder)
        self._inspection_tasks: dict[str, asyncio.Task[None]] = {}
        self._validation_caches: OrderedDict[tuple[str, str], NodeCache] = OrderedDict()

    def _validation_cache(self, project_id: str, cache_key: str) -> NodeCache:
        """The incremental-validation cache of one editing session (a client-chosen key, per project)."""
        key = (project_id, cache_key)
        cache = self._validation_caches.pop(key, None) or NodeCache()
        self._validation_caches[key] = cache
        while len(self._validation_caches) > MAX_VALIDATION_CACHES:
            self._validation_caches.popitem(last=False)
        return cache

    @property
    def live(self) -> LiveHub:
        """The live co-editing rooms of this process (ISS-0121); Redis pub/sub joins processes in shared_memory mode."""
        if self._live is None or self._live.store is not self.store:
            bus = RedisBus(settings.REDIS_URL) if settings.ORCHESTRATION_BACKEND == "shared_memory" else None
            self._live = LiveHub(self.store, self._colour_slots, initials, bus)
        return self._live

    async def _colour_slots(self, graph_id: str, project_id: str) -> dict[str, int]:
        """Presence colour of everyone who commented on the graph: the same slot their comment pins use."""
        return graph_threads.colours(await self._graph_comments(graph_id, project_id))

    async def close_live(self) -> None:
        if self._live is not None:
            await self._live.close()
            self._live = None

    @staticmethod
    def components() -> dict[str, Any]:
        return {
            **catalog(),
            "mgir_version": MGIR_VERSION,
            "limits": MODEL_STUDIO.model_dump(),
            "target": GraphTarget.model_json_schema(),
        }

    @staticmethod
    def templates(modality: str | None = None, task_id: str | None = None) -> list[TemplateChoice]:
        """The starter graphs; with a modality or task, only the fitting ones, ranked (the new-model wizard)."""
        if modality is None and task_id is None:
            return listed()
        return ranked(modality, task_id)

    @staticmethod
    def template(template_id: str) -> dict[str, Any] | None:
        return get_template(template_id)

    @staticmethod
    def schema() -> dict[str, Any]:
        return ModelPackage.model_json_schema()

    @staticmethod
    def _validate_sync(
        package: ModelPackage,
        run_dry: bool,
        definition: str | None = None,
        target: GraphTarget | None = None,
        library: list[Component] | None = None,
        cache: NodeCache | None = None,
        changed_nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        with scoped_components(library or []):
            analysis = analyze(package, definition=definition, cache=cache)
            result = report(analysis)
            if cache is not None:
                result["incremental"] = {
                    "evaluated": cache.evaluated,
                    "reused": cache.reused,
                    "downstream_of_changed": downstream_nodes(package, changed_nodes or [], definition),
                }
            if definition is None:
                seen = len(analysis.diagnostics)
                result["target"] = check_target(analysis, target or GraphTarget(), result["summary"])
                added = analysis.diagnostics[seen:]
                result["diagnostics"].extend(d.to_dict() for d in added)
                result["counts"]["errors"] += sum(1 for d in added if d.severity == "error")
                result["counts"]["warnings"] += sum(1 for d in added if d.severity == "warning")
                result["valid"] = result["valid"] and not any(d.severity == "error" for d in added)
            if run_dry and result["valid"] and definition is None:
                dry = ModelStudioController._dry_run(package, analysis)
                result["dry_run"] = dry
                if dry.get("refused"):
                    result["diagnostics"].append(
                        {"code": "W-DRYRUN-102", "message": f"Dry-run not run: {dry['error']}", "severity": "warning"}
                    )
                    result["counts"]["warnings"] += 1
                elif not dry.get("ok"):
                    code = "W-DRYRUN-101" if dry.get("mismatches") else "E-DRYRUN-001"
                    message = (
                        f"Dry-run shapes differ from the static ones: {dry['mismatches']}"
                        if dry.get("mismatches")
                        else f"Dry-run failed: {dry.get('error')}"
                    )
                    severity = "warning" if code.startswith("W-") else "error"
                    result["diagnostics"].append({"code": code, "message": message, "severity": severity})
                    result["valid"] = result["valid"] and severity != "error"
        return result

    @staticmethod
    def _dry_run(package: ModelPackage, analysis: Any) -> dict[str, Any]:
        """The dry-run: in this process for library-only graphs; through the custom component runner, under the
        execution policy, for graphs with custom components (ISS-0123)."""
        if not custom_ops(package):
            return dry_run(analysis)
        from backend.core.tenancy.identity.auth import auth_enabled

        isolation = settings.CUSTOM_CODE_ISOLATION
        try:
            check_graph_execution(settings.CUSTOM_CODE_EXECUTION, isolation, auth_enabled(), in_process=False)
            return dry_run_isolated(analysis, isolation)
        except (custom.CustomCodeDisabledError, CustomCodeSandboxError) as exc:
            return {"ok": False, "refused": True, "error": str(exc), "seconds": 0.0}

    async def custom_library(self, project_id: str) -> list[Component]:
        """The project's registered custom components as graph components (ISS-0123)."""
        return lower_registered(await asyncio.to_thread(self.custom_store.list, project_id))

    async def validate(
        self,
        package: ModelPackage,
        run_dry: bool = False,
        definition: str | None = None,
        target: GraphTarget | None = None,
        project_id: str = DEFAULT_PROJECT,
        cache_key: str | None = None,
        changed_nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        library = await self.custom_library(project_id)
        cache = self._validation_cache(project_id, cache_key) if cache_key else None
        return await asyncio.to_thread(
            self._validate_sync, package, run_dry, definition, target, library, cache, changed_nodes
        )

    async def generate_code(self, package: ModelPackage, project_id: str = DEFAULT_PROJECT) -> dict[str, Any]:
        library = await self.custom_library(project_id)

        def work() -> dict[str, Any]:
            with scoped_components(library):
                analysis = analyze(package)
                if analysis.errors:
                    raise CodegenError(
                        f"The graph has {len(analysis.errors)} error(s); fix them before generating code: "
                        + "; ".join(d.message for d in analysis.errors[:3])
                    )
                return generate(analysis)

        return await asyncio.to_thread(work)

    # ---- storage ---------------------------------------------------------------------------------------------

    async def list_graphs(self, project_id: str | None = None) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.store.list, project_id)

    async def create_graph(
        self, package: ModelPackage, project_id: str = DEFAULT_PROJECT, author: dict[str, str] | None = None
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.store.create, package, project_id, author)

    async def graph_project(self, graph_id: str) -> str:
        return await asyncio.to_thread(self.store.project, graph_id)

    async def get_graph(self, graph_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.store.get, graph_id)

    async def save_graph(
        self,
        graph_id: str,
        package: ModelPackage,
        author: dict[str, str] | None = None,
        base_revision: str | None = None,
    ) -> dict[str, Any]:
        result = await asyncio.to_thread(self.store.save, graph_id, package, author, base_revision)
        if self._live is not None and author is not None:
            await self._live.saved(graph_id, package.model_copy(update={"id": graph_id}).model_dump(mode="json"), author)
        return result

    async def delete_graph(self, graph_id: str) -> None:
        await asyncio.to_thread(self.store.delete, graph_id)

    async def revisions(self, graph_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.store.revisions, graph_id)

    async def revision(self, graph_id: str, digest: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.store.revision, graph_id, digest)

    def _diff_sync(self, graph_id: str, base: str, head: str, other_graph: str | None) -> dict[str, Any]:
        packages, entries = [], []
        for owner, revision in ((graph_id, base), (other_graph or graph_id, head)):
            graph = self.store.get(owner)
            # The saved working copy is always the latest revision (only the layout may differ, which is not diffed).
            digest = graph["revision"] if revision == WORKING_COPY else revision
            packages.append(ModelPackage.model_validate(self.store.revision(owner, digest)))
            entry = self.store.revision_entry(owner, digest)
            entries.append(
                {
                    **{k: entry.get(k) for k in ("hash", "number", "created_at", "parent", "author")},
                    "graph": {"id": owner, "name": graph["name"]},
                }
            )
        return {"base": entries[0], "head": entries[1], **diff_packages(packages[0], packages[1])}

    async def diff(
        self, graph_id: str, base: str, head: str = WORKING_COPY, other_graph: str | None = None
    ) -> dict[str, Any]:
        """Structural diff between two revisions (either may be the working copy); ``head`` is a revision of
        ``other_graph`` when that is given."""
        return await asyncio.to_thread(self._diff_sync, graph_id, base, head, other_graph)

    async def runs(
        self, graph_id: str, run_store: RunStore, project_id: str, revision: str | None = None
    ) -> list[dict[str, Any]]:
        """Stored runs of the project whose training step trained this graph (one revision, or all)."""
        await self.graph_project(graph_id)  # an unknown graph is a 404, not an empty list
        snapshots = await run_store.runs_with_step(TRAINING_STEP_TYPE, project_id)
        return graph_runs(snapshots, graph_id, revision)

    # ---- authoring: template sizing and code sync ----------------------------------------------------------------

    async def instantiate_template(self, template_id: str, request: dict[str, Any], project_id: str) -> dict[str, Any]:
        """A template sized for a dataset of the project (InstantiatedModel); raises DatasetError for an unknown one."""
        from backend.core.engines.datasets.store import DatasetError
        from backend.core.engines.model_studio.instantiate import instantiate
        from backend.core.tenancy.projects import project_of

        def work() -> dict[str, Any]:
            meta = self._datasets().get(request["dataset_id"])
            if project_of(meta) != project_id:
                raise DatasetError(f"Unknown dataset {request['dataset_id']!r}")
            return instantiate(
                template_id,
                meta,
                request["task_id"],
                request.get("num_classes"),
                request.get("name"),
                request.get("size"),
            )

        return await asyncio.to_thread(work)

    @staticmethod
    async def sync_code(request: dict[str, Any]) -> dict[str, Any]:
        """Edited generated code read back into graph changes (CodeSyncResult); nothing is saved."""
        from backend.core.engines.model_studio.code_sync import sync

        return await asyncio.to_thread(
            sync, request["package"], request.get("definition"), request["files"], request["base_content_hash"]
        )

    # ---- tensor inspector --------------------------------------------------------------------------------------

    def _datasets(self) -> Any:
        if self.dataset_store is None:
            from backend.core.engines.datasets.store import DatasetStore

            self.dataset_store = DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)
        return self.dataset_store

    @property
    def inspections(self) -> InspectionStore:
        return InspectionStore(self.store)

    def _prepare_inspection(self, graph_id: str, request: dict[str, Any], project_id: str) -> dict[str, Any]:
        """Check the request and store the queued record; raises InspectionError with what to change."""
        from backend.core.engines.datasets.store import DatasetError
        from backend.core.pipeline.engine.artifact_resolver import (
            ArtifactResolutionError,
            check_input_path,
            check_input_project,
        )

        if not 1 <= request["batch_size"] <= MODEL_STUDIO.max_inspection_batch:
            raise InspectionError(f"batch_size must be between 1 and {MODEL_STUDIO.max_inspection_batch}")
        try:
            dataset = self._datasets().get(request["dataset_id"])
        except DatasetError as exc:
            raise InspectionError(f"Unknown dataset '{request['dataset_id']}'; upload it on the Datasets page") from exc
        if dataset.get("project_id", DEFAULT_PROJECT) != project_id:
            raise InspectionError(f"Unknown dataset '{request['dataset_id']}'; upload it on the Datasets page")
        if request.get("checkpoint"):
            try:
                check_input_path(request["checkpoint"], "checkpoint")
                check_input_project(request["checkpoint"], "checkpoint", project_id)
            except ArtifactResolutionError as exc:
                raise InspectionError(str(exc)) from exc
        revision = request.get("revision") or self.store.get(graph_id)["revision"]
        entry = self.store.revision_entry(graph_id, revision)
        return self.inspections.new(
            graph_id,
            {
                "revision": revision,
                "revision_number": entry["number"],
                "dataset_id": request["dataset_id"],
                "dataset_name": dataset.get("name"),
                "dataset_path": dataset["path"],
                "split": request.get("split"),
                "batch_size": request["batch_size"],
                "seed": request["seed"],
                "checkpoint": request.get("checkpoint"),
                "project_id": project_id,
            },
        )

    def _inspect_sync(self, graph_id: str, record: dict[str, Any]) -> None:
        store = self.inspections
        record["status"] = "running"
        store.write(graph_id, record)
        try:
            package = ModelPackage.model_validate(self.store.revision(graph_id, record["revision"]))
            result = run_inspection(
                package,
                Path(record["dataset_path"]),
                record["split"],
                record["batch_size"],
                record["seed"],
                store.folder(graph_id, record["id"]),
                Path(record["checkpoint"]) if record["checkpoint"] else None,
            )
            record.update(status="completed", **result)
        except InspectionError as exc:
            record.update(status="failed", error=str(exc))
        except Exception as exc:  # a background job: every failure becomes the inspection's state
            logger.exception("Inspection %s of %s failed", record["id"], graph_id)
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        store.write(graph_id, record)

    async def start_inspection(self, graph_id: str, request: dict[str, Any], project_id: str) -> dict[str, Any]:
        """Queue one batch through the graph; it runs in a thread, off the event loop. Returns ``{job_id}``."""
        record = await asyncio.to_thread(self._prepare_inspection, graph_id, request, project_id)
        task = asyncio.create_task(asyncio.to_thread(self._inspect_sync, graph_id, record))
        self._inspection_tasks[record["id"]] = task
        task.add_done_callback(lambda _: self._inspection_tasks.pop(record["id"], None))
        return {"job_id": record["id"], "execution_id": None}

    @staticmethod
    def _inspection_view(record: dict[str, Any]) -> dict[str, Any]:
        hidden = ("dataset_path", "seed", "checkpoint", "project_id")
        return {k: v for k, v in record.items() if k not in hidden}

    async def list_inspections(self, graph_id: str) -> list[dict[str, Any]]:
        records = await asyncio.to_thread(self.inspections.list, graph_id, set(self._inspection_tasks))
        return [self._inspection_view(r) for r in records]

    async def get_inspection(self, graph_id: str, inspection_id: str) -> dict[str, Any]:
        record = await asyncio.to_thread(self.inspections.get, graph_id, inspection_id, set(self._inspection_tasks))
        return self._inspection_view(record)

    async def inspection_attention(
        self, graph_id: str, inspection_id: str, node: str, head: int, sample: int, query: str
    ) -> dict[str, Any]:
        record = await self.get_inspection(graph_id, inspection_id)
        if not (record["nodes"].get(node) or {}).get("has_attention"):  # also keeps the name out of file paths
            raise LookupError(f"Node '{node}' has no attention weights in this inspection")
        folder = self.inspections.folder(graph_id, inspection_id)
        return await asyncio.to_thread(attention_map, folder, node, head, sample, query)

    # ---- custom components ---------------------------------------------------------------------------------

    async def list_custom(self, project_id: str) -> list[dict[str, Any]]:
        return [custom.public(r) for r in await asyncio.to_thread(self.custom_store.list, project_id)]

    async def registered_custom(self, project_id: str) -> list[dict[str, Any]]:
        """The project's registered custom components as palette entries (usable in graphs, ISS-0123)."""
        records = await asyncio.to_thread(self.custom_store.list, project_id)
        entries = []
        for r in records:
            if r["status"] != "registered" or not r.get("ref"):
                continue
            entries.append(
                {
                    **manifest(lower_registered([r])[0]),
                    "params": r["params"],
                    "shape_rule": r["shape_rule"],
                    "ports": r["ports"],
                }
            )
        return entries

    async def create_custom(self, fields: dict[str, Any], project_id: str) -> dict[str, Any]:
        return custom.public(await asyncio.to_thread(self.custom_store.create, fields, project_id))

    async def update_custom(self, component_id: str, fields: dict[str, Any], project_id: str) -> dict[str, Any]:
        return custom.public(await asyncio.to_thread(self.custom_store.update, component_id, fields, project_id))

    async def delete_custom(self, component_id: str, project_id: str) -> None:
        await asyncio.to_thread(self.custom_store.delete, component_id, project_id)

    async def register_custom(self, component_id: str, project_id: str) -> dict[str, Any]:
        return custom.public(await asyncio.to_thread(self.custom_store.register, component_id, project_id))

    async def test_custom(
        self,
        component_id: str,
        project_id: str,
        input_shapes: dict[str, list[int]] | None,
        params: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Run the component's test at the CUSTOM_CODE_ISOLATION tier (refused unless check_execution allows it)."""
        from backend.core.tenancy.identity.auth import auth_enabled

        isolation = settings.CUSTOM_CODE_ISOLATION
        custom.check_execution(settings.CUSTOM_CODE_EXECUTION, isolation, auth_enabled())
        record = await asyncio.to_thread(self.custom_store.get, component_id, project_id)
        logger.info("Testing custom component %s (%s) at isolation %s", component_id, record["name"], isolation)
        result = await asyncio.to_thread(custom.run_test, record, input_shapes, params, MODEL_STUDIO, isolation)
        await asyncio.to_thread(self.custom_store.record_test, component_id, project_id, result)
        return result

    # ---- co-editing ------------------------------------------------------------------------------------------

    # Comment threads pinned to nodes are comments of the generic store (target_kind model_graph, anchor = node uid).

    async def _graph_comments(self, graph_id: str, project_id: str) -> list[dict[str, Any]]:
        await self.graph_project(graph_id)  # GraphNotFoundError for an unknown graph
        return await get_collaboration_store().list_comments(project_id, "model_graph", graph_id)

    async def _thread(self, graph_id: str, project_id: str, principal: Principal, comment_id: str) -> dict[str, Any]:
        labels = await asyncio.to_thread(node_labels, self.store, graph_id)
        try:
            return graph_threads.thread_view(
                await self._graph_comments(graph_id, project_id), comment_id, labels, principal
            )
        except KeyError as exc:
            raise CommentNotFoundError(f"Comment '{comment_id}' not found") from exc

    async def _mention_pool(self, graph_id: str, project_id: str) -> list[dict[str, Any]]:
        """Who an @handle can name: the project's members, and anyone who already commented on the graph."""
        members = await WorkspaceController.members(project_id)
        known = {m["user_id"] for m in members}
        for c in await self._graph_comments(graph_id, project_id):
            if c["author_id"] not in known:
                known.add(c["author_id"])
                members.append({"user_id": c["author_id"], "name": c["author_name"] or c["author_id"]})
        return members

    async def list_comments(self, graph_id: str, status: str, principal: Principal, project_id: str) -> dict[str, Any]:
        comments = await self._graph_comments(graph_id, project_id)
        labels = await asyncio.to_thread(node_labels, self.store, graph_id)
        return graph_threads.threads(comments, labels, principal, status)

    async def add_comment(
        self, graph_id: str, node_uid: str, text: str, principal: Principal, project_id: str
    ) -> dict[str, Any]:
        labels = await asyncio.to_thread(node_labels, self.store, graph_id)
        if node_uid not in labels:
            raise ValueError(f"The graph has no node '{node_uid}'; pin the comment to a node of the working copy")
        graph = await asyncio.to_thread(self.store.get, graph_id)
        target: dict[str, str | None] = {
            "kind": "model_graph",
            "id": graph_id,
            "label": str(graph.get("name") or graph_id),
        }
        members = await self._mention_pool(graph_id, project_id)
        try:
            created = await collaboration.create(
                get_collaboration_store(), principal, project_id, members, target, text, None, node_uid
            )
        except collaboration.CommentInvalidError as exc:
            raise ValueError(str(exc)) from exc
        thread = await self._thread(graph_id, project_id, principal, created["id"])
        await self._push_comment(graph_id, "added", thread)
        return thread

    async def reply_comment(
        self, graph_id: str, comment_id: str, text: str, principal: Principal, project_id: str
    ) -> dict[str, Any]:
        thread = await self._thread(graph_id, project_id, principal, comment_id)  # 404 unless a thread of this graph
        members = await self._mention_pool(graph_id, project_id)
        try:
            created = await collaboration.create(
                get_collaboration_store(), principal, project_id, members, {}, text, thread["id"]
            )
        except collaboration.CommentInvalidError as exc:
            raise ValueError(str(exc)) from exc
        comments = await self._graph_comments(graph_id, project_id)
        stored = next(c for c in comments if c["id"] == created["id"])
        await self._push_comment(graph_id, "replied", await self._thread(graph_id, project_id, principal, comment_id))
        return graph_threads.reply_view(stored, graph_threads.colours(comments), principal)

    async def resolve_comment(
        self, graph_id: str, comment_id: str, resolved: bool, principal: Principal, project_id: str
    ) -> dict[str, Any]:
        await self._thread(graph_id, project_id, principal, comment_id)
        await collaboration.update(get_collaboration_store(), principal, project_id, [], comment_id, None, resolved)
        thread = await self._thread(graph_id, project_id, principal, comment_id)
        await self._push_comment(graph_id, "resolved" if resolved else "reopened", thread)
        return thread

    async def _push_comment(self, graph_id: str, event: str, thread: dict[str, Any]) -> None:
        """Comment writes reach every open studio of the graph through its live room (ISS-0121)."""
        if self._live is not None:
            await self._live.push_comment(graph_id, event, to_jsonable_python(thread))

    async def _live_room(self, graph_id: str, you: dict[str, str], project_id: str) -> dict[str, Any]:
        """The room as this process knows it; without an open room the caller is alone and nothing changed live."""
        revisions = await asyncio.to_thread(self.store.revisions, graph_id)
        slots = graph_threads.colours(await self._graph_comments(graph_id, project_id))
        person = {**you, "initials": initials(you["name"]), "color": slots.get(you["id"], len(slots))}
        return {
            "graph_id": graph_id,
            "revision_number": revisions[0]["number"] if revisions else 0,
            "version": 0,
            "synced": True,
            "validated_by_server": False,
            "participants": [{"user": person, "you": True, "node_uid": None, "editing": False, "cursor": None}],
            "recent_changes": [],
        }

    async def live_room(self, graph_id: str, you: dict[str, str], project_id: str) -> dict[str, Any]:
        if self._live is not None:
            await self._live.refresh_slots(graph_id)
            room = self._live.snapshot(graph_id, you)
            if room is not None:
                return room
        return await self._live_room(graph_id, you, project_id)

    async def revision_code(self, graph_id: str, digest: str | None) -> dict[str, Any]:
        if digest:
            data = await self.revision(graph_id, digest)
        else:
            data = (await self.get_graph(graph_id))["package"]
        return await self.generate_code(ModelPackage.model_validate(data), await self.graph_project(graph_id))

    async def export_project(
        self, graph_id: str, digest: str | None, overrides: dict[str, Any] | None = None
    ) -> tuple[str, bytes]:
        """A zip of the standalone project (d12 §9) for the working copy or one revision."""
        if digest:
            data = await self.revision(graph_id, digest)
        else:
            data = (await self.get_graph(graph_id))["package"]
        return await asyncio.to_thread(export_project, ModelPackage.model_validate(data), overrides)
