"""Model Studio API (d09 §14, d12 §11): /model-studio/* for the catalog and analysis, /model-graphs/* for storage."""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, Field

from backend.api.schemas.common import JobAccepted
from backend.api.schemas.custom_components import (
    CustomComponent,
    CustomComponentInput,
    CustomComponentTestRequest,
    CustomComponentTestResult,
)
from backend.api.schemas.graph_comments import (
    GraphComment,
    GraphCommentInput,
    GraphCommentList,
    GraphCommentPatch,
    GraphCommentReply,
    GraphReplyInput,
    LiveRoom,
)
from backend.api.schemas.inspections import AttentionMap, Inspection, InspectionRequest
from backend.api.schemas.model_studio import GraphDiff, GraphRun, ModalityTasks
from backend.api.schemas.studio_capabilities import StudioCapabilities
from backend.controllers import dependents
from backend.controllers.model_studio_controller import WORKING_COPY, ModelStudioController
from backend.controllers.studio_capabilities import studio_capabilities
from backend.core.engines.model_studio.codegen import CodegenError
from backend.core.engines.model_studio.config import GraphTarget
from backend.core.engines.model_studio.custom_components import (
    CustomCodeDisabledError,
    CustomComponentConflictError,
    CustomComponentError,
    CustomComponentNotFoundError,
)
from backend.core.engines.model_studio.custom_sandbox import CustomCodeSandboxError
from backend.core.engines.model_studio.inspector import InspectionError, InspectionNotFoundError
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import GraphConflictError, GraphNotFoundError
from backend.core.engines.model_studio.templates import TemplateChoice
from backend.core.engines.model_studio.wizard import modality_tasks
from backend.core.features.collaboration.store import CommentNotFoundError
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import (
    action_for,
    current_principal,
    current_project,
    require_websocket_token,
    websocket_subprotocol,
)

logger = logging.getLogger(__name__)

studio_router = APIRouter(prefix="/model-studio", tags=["model-studio"])
_controller = ModelStudioController()


def get_model_studio_controller() -> ModelStudioController:
    return _controller


def get_run_store() -> RunStore:
    """The run history (GET /model-graphs/{id}/runs); 503 when it did not start."""
    from backend.dependencies.controller import get_orchestrator

    store = get_orchestrator().run_store
    if store is None:
        raise HTTPException(status_code=503, detail="Run history is not available (the run store did not start)")
    return store


def _author(request: Request) -> dict[str, str]:
    """Who saves a revision, as the revision history shows it."""
    principal = current_principal(request)
    return {"id": principal.user_id or principal.subject, "name": principal.name}


async def _graph_in_project(request: Request) -> None:
    """Routes that name a graph answer 404 for a graph of another project (ISS-0045), as for an unknown one."""
    graph_id = request.path_params.get("graph_id")
    if graph_id:
        await _check_graph_project(graph_id, request)


async def _check_graph_project(graph_id: str, request: Request) -> None:
    try:
        project_id = await _controller.graph_project(graph_id)
    except GraphNotFoundError:
        return  # the route reports the unknown graph
    if project_id != current_project(request):
        raise HTTPException(status_code=404, detail=f"Model graph '{graph_id}' not found")


graphs_router = APIRouter(prefix="/model-graphs", tags=["model-studio"], dependencies=[Depends(_graph_in_project)])


class PackageRequest(BaseModel):
    package: ModelPackage = Field(..., description="MGIR model package")


class SaveGraphRequest(PackageRequest):
    base_revision: str | None = Field(
        default=None,
        description="The revision (content hash) the caller edited; 409 when the graph has been saved since. Omitted = overwrite.",
    )


class ValidateRequest(PackageRequest):
    dry_run: bool = Field(default=False, description="Also build the generated module and run one forward pass")
    definition: str | None = Field(
        default=None, description="Check this definition on its own (subgraph editing); default: the main model"
    )
    target: GraphTarget | None = Field(
        default=None, description="Run target for passes P4/P5 (backend, device, precision); default: torch, auto, fp32"
    )
    cache_key: str | None = Field(
        default=None,
        max_length=128,
        description="Editing-session key: validation then re-checks only nodes whose parameters or input types "
        "changed since the last call with this key, with a result equal to a full validation; the response adds "
        "`incremental` (evaluated, reused, downstream_of_changed)",
    )
    changed_nodes: list[str] | None = Field(
        default=None,
        max_length=1000,
        description="Node ids the client edited; only used to report `incremental.downstream_of_changed` (the cache "
        "decides what to re-check, so a wrong hint cannot change the result)",
    )


@studio_router.get("/capabilities", response_model=StudioCapabilities)
def get_capabilities() -> dict[str, Any]:
    """What this server can train: programs, tasks, the component catalog's hash, custom code and devices."""
    return studio_capabilities()


@studio_router.get("/components")
async def get_components(
    request: Request, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> dict[str, Any]:
    """Component catalog for the palette and inspector (mirrors GET /pipelines/stages). The project's registered custom
    components are in ``components`` too (``source: custom``, usable in graphs, ISS-0123) and, with their source
    fields, under ``custom_components``."""
    catalog = controller.components()
    custom = await controller.registered_custom(current_project(request))
    return {**catalog, "components": [*catalog["components"], *custom], "custom_components": custom}


def _custom_fields(body: CustomComponentInput) -> dict[str, Any]:
    return body.model_dump(by_alias=True)


@studio_router.get("/custom-components", response_model=list[CustomComponent])
async def list_custom_components(
    request: Request, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> list[dict[str, Any]]:
    """The project's custom components (drafts and registered), latest change first."""
    return await controller.list_custom(current_project(request))


@studio_router.post("/custom-components", response_model=CustomComponent, status_code=201)
async def create_custom_component(
    body: CustomComponentInput,
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Create a draft. The source is parsed to check it, never run."""
    try:
        return await controller.create_custom(_custom_fields(body), current_project(request))
    except CustomComponentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@studio_router.put("/custom-components/{component_id}", response_model=CustomComponent)
async def update_custom_component(
    component_id: str,
    body: CustomComponentInput,
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Update a draft; changing the source of a registered component makes it a draft of its next version."""
    try:
        return await controller.update_custom(component_id, _custom_fields(body), current_project(request))
    except CustomComponentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CustomComponentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@studio_router.delete("/custom-components/{component_id}", status_code=204)
async def delete_custom_component(
    component_id: str, request: Request, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> Response:
    try:
        await controller.delete_custom(component_id, current_project(request))
    except CustomComponentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=204)


@studio_router.post("/custom-components/{component_id}/test", response_model=CustomComponentTestResult)
async def test_custom_component(
    component_id: str,
    request: Request,
    body: CustomComponentTestRequest | None = None,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """'Run Test': one forward pass outside the API process, in a resource-limited child process or a hardened
    container (CUSTOM_CODE_ISOLATION; d17, ISS-0122), compared with the shape rule. 403 when this server does not run
    custom code (CUSTOM_CODE_EXECUTION, or authentication on without the container tier); 503 when the container tier
    cannot run (Docker, image or deploy runner unavailable)."""
    try:
        return await controller.test_custom(
            component_id,
            current_project(request),
            body.input_shapes if body else None,
            body.params if body else None,
        )
    except CustomComponentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CustomCodeDisabledError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except CustomCodeSandboxError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@studio_router.post("/custom-components/{component_id}/register", response_model=CustomComponent)
async def register_custom_component(
    component_id: str, request: Request, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> dict[str, Any]:
    """'Register': needs a passing test of the current source (409 otherwise)."""
    try:
        return await controller.register_custom(component_id, current_project(request))
    except CustomComponentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CustomComponentConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@studio_router.get("/tasks", response_model=list[ModalityTasks])
async def get_tasks() -> list[ModalityTasks]:
    """Modalities and the tasks a starter template exists for (new-model wizard, steps 1-2)."""
    return [ModalityTasks.model_validate(m) for m in modality_tasks()]


@studio_router.get("/templates", response_model=list[TemplateChoice], response_model_exclude_none=True)
async def get_templates(
    modality: str | None = Query(None, description="rank for this modality (vision, text, tabular, time_series)"),
    task_id: str | None = Query(None, description="rank for this task, e.g. 'classification'"),
    dataset_id: str | None = Query(
        None, description="the dataset the model is for (accepted; not used for ranking yet)"
    ),
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> list[TemplateChoice]:
    """Starter graphs. With ``modality`` or ``task_id``: the fitting ones ranked, with size estimates (d21)."""
    return controller.templates(modality, task_id)


@studio_router.get("/schema")
async def get_schema(controller: ModelStudioController = Depends(get_model_studio_controller)) -> dict[str, Any]:
    """JSON Schema of the MGIR document, generated from the pydantic models."""
    return controller.schema()


@studio_router.post("/validate")
async def validate_graph(
    request: ValidateRequest,
    http_request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Static checks; with ``dry_run``, one forward pass. A graph with the project's custom components dry-runs in the
    custom component runner, only where the server runs custom code (else warning W-DRYRUN-102)."""
    return await controller.validate(
        request.package,
        run_dry=request.dry_run,
        definition=request.definition,
        target=request.target,
        project_id=current_project(http_request),
        cache_key=request.cache_key,
        changed_nodes=request.changed_nodes,
    )


@studio_router.post("/codegen")
async def generate_code(
    request: PackageRequest,
    http_request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    try:
        return await controller.generate_code(request.package, current_project(http_request))
    except CodegenError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@graphs_router.get("")
async def list_graphs(
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> list[dict[str, Any]]:
    """The current project's graphs (``X-Project-Id``)."""
    return await controller.list_graphs(current_project(request))


@graphs_router.post("", status_code=201)
async def create_graph(
    request: PackageRequest,
    http_request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    return await controller.create_graph(request.package, current_project(http_request), _author(http_request))


@graphs_router.get("/{graph_id}")
async def get_graph(
    graph_id: str, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> dict[str, Any]:
    try:
        return await controller.get_graph(graph_id)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.put("/{graph_id}")
async def save_graph(
    graph_id: str,
    request: SaveGraphRequest,
    http_request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    try:
        return await controller.save_graph(graph_id, request.package, _author(http_request), request.base_revision)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except GraphConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@graphs_router.delete("/{graph_id}", status_code=204)
async def delete_graph(
    graph_id: str,
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
    force: bool = Query(False, description="delete although something uses it (the users are then left pointing at nothing)"),
) -> Response:
    """Delete a model graph; refused with 409 (naming them) while a saved pipeline or a recipe uses it or a registered
    model was trained from it, unless ``force`` is set."""
    users = await dependents.users_of_graph(current_project(request), graph_id)
    if users and not force:
        raise HTTPException(status_code=409, detail=dependents.refusal("model graph", users))
    try:
        await controller.delete_graph(graph_id)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=204)


@graphs_router.get("/{graph_id}/revisions")
async def list_revisions(
    graph_id: str, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> list[dict[str, Any]]:
    try:
        return await controller.revisions(graph_id)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/revisions/{revision}")
async def get_revision(
    graph_id: str, revision: str, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> dict[str, Any]:
    try:
        return await controller.revision(graph_id, revision)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/diff", response_model=GraphDiff)
async def diff_revisions(
    graph_id: str,
    request: Request,
    base: str | None = Query(
        None, description="revision hash of this graph, or 'working'; needed unless other_graph is given"
    ),
    head: str = Query(WORKING_COPY, description="revision hash, or 'working' for the working copy"),
    other_graph: str | None = Query(
        None, description="another graph of the project: head is then one of its revisions, and base defaults to working"
    ),
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Structural diff between two revisions (nodes by uid, settings, edges, size deltas); the GraphDiff screen.

    With ``other_graph``, from this graph (base) to that one (head): a copy keeps its nodes' uids, so its unchanged
    nodes match."""
    if other_graph is not None:
        await _check_graph_project(other_graph, request)
    elif base is None:
        raise HTTPException(
            status_code=422, detail="Name a revision in 'base', or another graph to compare with in 'other_graph'"
        )
    try:
        return await controller.diff(graph_id, base or WORKING_COPY, head, other_graph)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/runs", response_model=list[GraphRun])
async def graph_runs(
    graph_id: str,
    request: Request,
    revision: str | None = Query(None, description="one revision hash; all when omitted"),
    controller: ModelStudioController = Depends(get_model_studio_controller),
    run_store: RunStore = Depends(get_run_store),
) -> list[dict[str, Any]]:
    """Pipeline runs of this project that trained a revision of this graph, newest first, with headline metrics."""
    try:
        return await controller.runs(graph_id, run_store, current_project(request), revision)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/comments", response_model=GraphCommentList)
async def list_comments(
    graph_id: str,
    request: Request,
    status: Literal["open", "resolved", "all"] = Query("open", description="threads to list"),
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Comment threads on the graph, latest activity first, with the open and resolved counts (CoEditing). They are
    comments of the project's comment store: ``GET /comments?target_kind=model_graph`` lists them too, and
    ``PATCH``/``DELETE /comments/{id}`` edit and delete them."""
    try:
        return await controller.list_comments(graph_id, status, current_principal(request), current_project(request))
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.post("/{graph_id}/comments", response_model=GraphComment, status_code=201)
async def add_comment(
    graph_id: str,
    body: GraphCommentInput,
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Start a thread pinned to a node uid of the working copy."""
    try:
        created = await controller.add_comment(
            graph_id, body.node_uid, body.text, current_principal(request), current_project(request)
        )
        annotate(request, resource_id=created["id"], resource_label=created["node_label"], summary=body.text[:80])
        return created
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@graphs_router.post("/{graph_id}/comments/{comment_id}/replies", response_model=GraphCommentReply, status_code=201)
async def reply_comment(
    graph_id: str,
    comment_id: str,
    body: GraphReplyInput,
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    try:
        created = await controller.reply_comment(
            graph_id, comment_id, body.text, current_principal(request), current_project(request)
        )
        annotate(request, resource_id=created["id"], resource_label="reply", summary=body.text[:80])
        return created
    except (GraphNotFoundError, CommentNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@graphs_router.patch("/{graph_id}/comments/{comment_id}", response_model=GraphComment)
async def resolve_comment(
    graph_id: str,
    comment_id: str,
    body: GraphCommentPatch,
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Resolve or reopen a thread (records who resolved it and when)."""
    try:
        resolved = await controller.resolve_comment(
            graph_id, comment_id, body.resolved, current_principal(request), current_project(request)
        )
        annotate(request, resource_id=comment_id, resource_label=resolved["node_label"])
        return resolved
    except (GraphNotFoundError, CommentNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/live", response_model=LiveRoom)
async def live_room(
    graph_id: str, request: Request, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> dict[str, Any]:
    """The live room snapshot: everyone in this process's room of the graph (the caller listed as ``you``), their
    cursors and selections, and the latest changes by others. The room itself is the WebSocket on the same path."""
    try:
        return await controller.live_room(graph_id, _author(request), current_project(request))
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.post("/{graph_id}/inspections", response_model=JobAccepted, status_code=202)
async def start_inspection(
    graph_id: str,
    body: InspectionRequest,
    request: Request,
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """'Run One Batch': run one batch of a dataset through the graph and record per-node tensor statistics. The
    job id is the inspection id; poll GET .../inspections/{id}."""
    try:
        return await controller.start_inspection(graph_id, body.model_dump(), current_project(request))
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InspectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/inspections", response_model=list[Inspection])
async def list_inspections(
    graph_id: str, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> list[dict[str, Any]]:
    """The graph's inspections, latest first."""
    try:
        return await controller.list_inspections(graph_id)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/inspections/{inspection_id}", response_model=Inspection)
async def get_inspection(
    graph_id: str, inspection_id: str, controller: ModelStudioController = Depends(get_model_studio_controller)
) -> dict[str, Any]:
    try:
        return await controller.get_inspection(graph_id, inspection_id)
    except (GraphNotFoundError, InspectionNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/inspections/{inspection_id}/attention", response_model=AttentionMap)
async def get_attention(
    graph_id: str,
    inspection_id: str,
    node: str = Query(..., description="node id"),
    head: int = Query(0, ge=0, description="head index"),
    sample: int = Query(0, ge=0, description="sample index in the batch"),
    query: Literal["cls", "mean"] = Query("cls", description="query token"),
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    """Attention map of one head for one sample of an attention node, pooled to at most 12 x 12."""
    try:
        return await controller.inspection_attention(graph_id, inspection_id, node, head, sample, query)
    except (GraphNotFoundError, InspectionNotFoundError, LookupError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InspectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/code")
async def get_code(
    graph_id: str,
    revision: str | None = Query(default=None, description="Revision hash; the working copy when omitted"),
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> dict[str, Any]:
    try:
        return await controller.revision_code(graph_id, revision)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CodegenError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@graphs_router.get("/{graph_id}/export")
async def export_graph_project(
    graph_id: str,
    revision: str | None = Query(default=None, description="Revision hash; the working copy when omitted"),
    task: Literal["auto", "classification", "regression"] | None = Query(
        default=None, description="Task written into the training recipe"
    ),
    target_column: str | None = Query(default=None, description="Label column written into the recipe"),
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> Response:
    """Standalone project (model, plain PyTorch training, self-test) as a zip (d12 §9)."""
    overrides = {k: v for k, v in {"task": task, "target_column": target_column}.items() if v is not None}
    try:
        name, data = await controller.export_project(graph_id, revision, overrides)
    except GraphNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(
        content=data, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{name}"'}
    )


# The live editing room (d21 CoEditing, ISS-0121). A separate router: the graphs router's project check reads the HTTP
# request, and a WebSocket carries its token and project in the handshake instead (require_websocket_token).
live_router = APIRouter(prefix="/model-graphs", tags=["model-studio"])


@live_router.websocket("/{graph_id}/live")
async def live_socket(
    websocket: WebSocket,
    graph_id: str,
    _auth: None = Depends(require_websocket_token),
    controller: ModelStudioController = Depends(get_model_studio_controller),
) -> None:
    """Join the graph's live room: presence, cursors, selections and edits as operations (see LiveOpsFrame and
    LiveServerFrame). Needs the role that edits the graph (the same action as PUT /model-graphs/{id}) in the graph's
    project."""
    principal = websocket.state.principal
    action = action_for("PUT", f"/model-graphs/{graph_id}")
    if not principal.can(action):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=f"Your role does not allow this ({action})")
        return
    try:
        project_id = await controller.graph_project(graph_id)
    except GraphNotFoundError:
        project_id = None
    if project_id is None or project_id != websocket.state.project_id:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=f"Model graph '{graph_id}' not found")
        return
    await websocket.accept(subprotocol=websocket_subprotocol(websocket))

    async def send(frame: dict[str, Any]) -> None:
        await websocket.send_json(frame)

    user = {"id": principal.user_id or principal.subject, "name": principal.name}
    hub = controller.live
    connection_id = await hub.join(graph_id, project_id, user, send)
    try:
        while True:
            try:
                frame = await websocket.receive_json()
            except ValueError:
                await send({"type": "error", "message": "Frames are JSON objects"})
                continue
            await hub.handle(connection_id, frame)
    except WebSocketDisconnect:
        pass
    finally:
        await hub.leave(connection_id)
