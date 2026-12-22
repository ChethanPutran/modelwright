"""Data sources (d21 "DataSources"): the provider catalog, the project's storage connections with a live status,
and Hugging Face Hub search, details and import.

HTTP only: the work is in ``core/features/data_sources`` (``DataSourceService``). Hub calls are proxied through the polite HTTP
client and not stored; an import is a background job recorded in ``dataset_imports``.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.api.schemas.common import JobAccepted
from backend.api.schemas.data_sources import (
    DATA_SOURCE_PROVIDERS_EXAMPLE,
    HUB_FILTERS_EXAMPLE,
    HUB_SEARCH_EXAMPLE,
    STORAGE_CONNECTIONS_EXAMPLE,
    DataSourceProvider,
    HubFilter,
    HubImportRequest,
    HubItemDetails,
    HubSearchPage,
    StorageConnection,
    StorageConnectionCreate,
    StorageConnectionUpdate,
    StorageImportRequest,
    StorageListing,
)
from backend.api.schemas.forms import CreateForm
from backend.controllers import create_forms
from backend.core.engines.datasets.store import DatasetError
from backend.core.features.data_sources import (
    DataSourceError,
    DataSourceNotFoundError,
    DataSourceService,
    HubUnreachableError,
    ProviderUnavailableError,
)
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal
from backend.dependencies.data import get_data_source_service

router = APIRouter(prefix="/data-sources", tags=["data sources"])
MAX_RESULTS = 50
DEFAULT_PAGE, MAX_PAGE = 100, 500


def _example(value: Any) -> dict[int | str, dict[str, Any]]:
    return {200: {"content": {"application/json": {"example": value}}}}


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, DataSourceNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ProviderUnavailableError):
        return HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(exc))
    if isinstance(exc, HubUnreachableError):
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))


@router.get("/providers", response_model=list[DataSourceProvider], responses=_example(DATA_SOURCE_PROVIDERS_EXAMPLE))
async def list_providers() -> list[dict[str, Any]]:
    """Hubs and storage kinds with their availability (the hubs, S3, GCS, Azure, Hugging Face buckets and local folders are built)."""
    return DataSourceService.providers()


@router.get("/connections", response_model=list[StorageConnection], responses=_example(STORAGE_CONNECTIONS_EXAMPLE))
async def list_connections(
    project_id: str = Depends(auth.current_project), service: DataSourceService = Depends(get_data_source_service)
) -> list[dict[str, Any]]:
    """The project's storage connections, each checked now."""
    return await service.connections(project_id)


@router.get("/forms/connection", response_model=CreateForm)
async def get_connection_form() -> CreateForm:
    """The fields of the Add Connection and Edit Connection dialogs."""
    return create_forms.connection_form()


@router.post("/connections", response_model=StorageConnection, status_code=status.HTTP_201_CREATED)
async def create_connection(
    body: StorageConnectionCreate,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: DataSourceService = Depends(get_data_source_service),
) -> dict[str, Any]:
    """Add a storage connection. Credentials are named by project secret and never returned."""
    try:
        created = await service.add_connection(project_id, body.model_dump(), principal.user_id or principal.subject)
    except DataSourceError as exc:
        raise _http_error(exc) from exc
    annotate(
        request, action="connection_created", resource_id=created["id"], resource_label=created["uri"], summary=created["uri"]
    )
    return created


@router.patch("/connections/{connection_id}", response_model=StorageConnection)
async def update_connection(
    connection_id: str,
    body: StorageConnectionUpdate,
    request: Request,
    project_id: str = Depends(auth.current_project),
    service: DataSourceService = Depends(get_data_source_service),
) -> dict[str, Any]:
    """Change a connection's folder or bucket, access or credentials secret; the result is checked again."""
    try:
        updated = await service.update_connection(project_id, connection_id, body.model_dump(exclude_unset=True))
    except DataSourceError as exc:
        raise _http_error(exc) from exc
    annotate(
        request, action="connection_updated", resource_id=connection_id, resource_label=updated["uri"], summary=updated["uri"]
    )
    return updated


@router.delete("/connections/{connection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_connection(
    connection_id: str,
    request: Request,
    project_id: str = Depends(auth.current_project),
    service: DataSourceService = Depends(get_data_source_service),
) -> Response:
    """Forget a connection. Nothing in the bucket or folder is touched."""
    try:
        await service.remove_connection(project_id, connection_id)
    except DataSourceError as exc:
        raise _http_error(exc) from exc
    annotate(request, action="connection_deleted", resource_id=connection_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/connections/{connection_id}/objects", response_model=StorageListing)
async def browse_connection(
    connection_id: str,
    path: str = Query("", description="a folder, relative to the connection's root; empty = the root"),
    cursor: str | None = Query(None, description="from next_cursor"),
    limit: int = Query(DEFAULT_PAGE, ge=1, le=MAX_PAGE),
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: DataSourceService = Depends(get_data_source_service),
) -> dict[str, Any]:
    """One page of the folders and files of a connection. It reads through the connection's stored credentials, so it
    needs the write role, like importing."""
    auth.require(principal, "write")
    try:
        return await service.browse(project_id, connection_id, path, cursor, limit)
    except DataSourceError as exc:
        raise _http_error(exc) from exc


@router.post("/connections/{connection_id}/imports", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def import_from_connection(
    connection_id: str,
    body: StorageImportRequest,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: DataSourceService = Depends(get_data_source_service),
) -> dict[str, Any]:
    """Copy the picked files and folders of a connection into a new dataset, or the next version of ``dataset_id``;
    follow the job at GET /jobs/{job_id}. The dataset limit applies to the whole selection."""
    try:
        started = await service.start_storage_import(
            project_id, connection_id, body.model_dump(), principal.user_id or principal.subject
        )
    except (DataSourceError, DatasetError) as exc:
        raise _http_error(exc) from exc
    annotate(
        request,
        action="dataset_imported",
        resource_id=connection_id,
        summary=f"{len(body.paths)} path(s) from a connection",
    )
    return started


@router.get("/{provider_id}/filters", response_model=list[HubFilter], responses=_example(HUB_FILTERS_EXAMPLE))
async def list_filters(
    provider_id: str,
    q: str | None = Query(None, description="search text"),
    type: Literal["datasets", "models"] = Query("datasets"),
    project_id: str = Depends(auth.current_project),
    service: DataSourceService = Depends(get_data_source_service),
) -> list[dict[str, Any]]:
    """Filter chips of the hub; those matching the kinds of data the project holds are suggested."""
    try:
        return await service.filters(provider_id, type, project_id)
    except DataSourceError as exc:
        raise _http_error(exc) from exc


@router.get("/{provider_id}/search", response_model=HubSearchPage, responses=_example(HUB_SEARCH_EXAMPLE))
async def search(
    provider_id: str,
    q: str = Query("", description="search text"),
    type: Literal["datasets", "models"] = Query("datasets"),
    sort: str = Query("downloads", description="one of the provider's sort_options values"),
    filters: str | None = Query(None, description="comma-separated HubFilter ids"),
    limit: int = Query(20, ge=1, le=MAX_RESULTS),
    cursor: str | None = Query(None, description="from next_cursor"),
    token_secret: str | None = Query(None, description="project secret with the hub's credentials (Kaggle)"),
    project_id: str = Depends(auth.current_project),
    service: DataSourceService = Depends(get_data_source_service),
) -> dict[str, Any]:
    """Hub search results with downloads, licence and a usability assessment; imported ones say so."""
    chosen = [f for f in (filters or "").split(",") if f]
    try:
        return await service.search(
            provider_id, project_id, q.strip(), type, sort, chosen, limit, cursor, token_secret
        )
    except DataSourceError as exc:
        raise _http_error(exc) from exc


@router.get("/{provider_id}/details", response_model=HubItemDetails)
async def item_details(
    provider_id: str,
    ref: str = Query(..., description="e.g. 'eye-research/aptos-2019-blindness'"),
    token_secret: str | None = Query(None, description="project secret with the hub's credentials (Kaggle)"),
    project_id: str = Depends(auth.current_project),
    service: DataSourceService = Depends(get_data_source_service),
) -> dict[str, Any]:
    """Configs, splits, columns and Parquet size of a Hub dataset, for the Import dialog."""
    try:
        return await service.details(provider_id, ref, project_id, token_secret)
    except DataSourceError as exc:
        raise _http_error(exc) from exc


@router.post("/{provider_id}/imports", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def start_import(
    provider_id: str,
    body: HubImportRequest,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: DataSourceService = Depends(get_data_source_service),
) -> dict[str, Any]:
    """Import a Hub dataset's Parquet files as a new dataset, or as the next version of ``dataset_id``; follow the
    job at GET /jobs/{job_id}."""
    try:
        return await service.start_import(
            provider_id, project_id, body.model_dump(), principal.user_id or principal.subject
        )
    except (DataSourceError, DatasetError) as exc:
        raise _http_error(exc) from exc
