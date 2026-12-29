"""Dataset uploads: POST /datasets/upload, GET /datasets, GET /datasets/{id}/details, DELETE /datasets/{id}."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from backend.api.schemas.base import Page
from backend.api.schemas.data_pipelines import DataInputColumns
from backend.api.schemas.datasets import (
    DatasetEda,
    DatasetEpisode,
    DatasetEpisodes,
    DatasetKind,
    DatasetProfile,
    DatasetQualityCheck,
    DatasetRows,
    DatasetSampleRef,
    DatasetStatistics,
    DatasetSummary,
    DatasetVersion,
    DatasetVersionDiff,
    TargetSetting,
)
from backend.controllers import dataset_readers
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets.explorer import SampleNotFoundError
from backend.core.engines.datasets.profile import ProfileError
from backend.core.engines.datasets.store import KIND_LABELS, KIND_SHORT_LABELS, DatasetError, DatasetTooLargeError
from backend.core.engines.datasets.variants import Variant
from backend.core.tenancy.identity.auth import current_project

VARIANT_HELP = (
    "only the synthetic or the original rows of a data-pipeline build (it records which are synthetic); "
    "a version without that record has only original rows"
)
router = APIRouter(prefix="/datasets", tags=["datasets"])
_controller: DatasetController | None = None


def get_dataset_controller() -> DatasetController:
    global _controller  # one controller per process; settings are read on first use
    if _controller is None:
        _controller = DatasetController()
    return _controller


class Dataset(BaseModel):
    id: str
    name: str = Field(..., description="Uploaded file name")
    path: str = Field(..., description="Server path to give a pipeline stage as its input")
    kind: DatasetKind
    kind_label: str = Field("", description="Display name of kind (filled in from kind)")
    kind_short_label: str = Field("", description="The kind in a word, for lists ('Images'; filled in from kind)")
    title: str = Field("", description="The name without its file extension, for lists (filled in from name)")
    version: str | None = Field(
        None, description="'v3': uploads of the same file name in a project are versions of one dataset, oldest v1"
    )
    size_bytes: int
    files: int
    created_at: float
    project_id: str = Field("default", description="The project the dataset belongs to")

    @model_validator(mode="after")
    def _fill_kind_label(self) -> Dataset:
        self.kind_label = KIND_LABELS[self.kind]
        self.kind_short_label = KIND_SHORT_LABELS[self.kind]
        self.title = self.name.rsplit(".", 1)[0] if "." in self.name.strip(".") else self.name
        return self


@router.post("/upload", response_model=Dataset, status_code=201)
async def upload_dataset(
    request: Request,
    file: UploadFile = File(..., description="CSV, Parquet, JSONL, JSON, TXT, or a ZIP (e.g. an image folder)"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> Dataset:
    try:
        return Dataset(**await controller.upload(file, current_project(request)))
    except DatasetTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("", response_model=list[Dataset])
async def list_datasets(
    request: Request, controller: DatasetController = Depends(get_dataset_controller)
) -> list[Dataset]:
    """The current project's datasets (``X-Project-Id``), newest first."""
    return [Dataset(**m) for m in await controller.list(current_project(request))]


@router.get("/{dataset_id}/details")
async def dataset_details(
    dataset_id: str, request: Request, controller: DatasetController = Depends(get_dataset_controller)
) -> dict[str, Any]:
    """A dataset of the current project with its files and the first records of a text file."""
    try:
        return await controller.details(dataset_id, current_project(request))
    except DatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: str, request: Request, controller: DatasetController = Depends(get_dataset_controller)
) -> Response:
    """Delete a dataset; refused with 409 (naming them) while a labeling task, data pipeline, saved training pipeline,
    training recipe or automation reads it."""
    project_id = current_project(request)
    try:
        dataset = await controller.meta(dataset_id, project_id)  # 404 first for a dataset that is not here
        readers = await dataset_readers.readers(project_id, dataset)
        if readers:
            raise HTTPException(status_code=409, detail=dataset_readers.refusal(readers))
        await controller.delete(dataset_id, project_id)
    except DatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=204)


# ---------------------------------------------------------------- explorer (d21 "Datasets", "DatasetExplorer")

DEFAULT_SAMPLE_PAGE = 60
DEFAULT_ITEM_PAGE = 50
MAX_PAGE = 500


def _page(items: list[dict[str, Any]], cursor: str | None, limit: int) -> Page[DatasetSampleRef]:
    """One page of ``items``; the cursor is the offset of the page's first item."""
    if cursor is not None and not cursor.isdigit():
        raise HTTPException(status_code=422, detail="Invalid cursor")
    start = int(cursor or 0)
    end = start + limit
    return Page[DatasetSampleRef](
        items=[DatasetSampleRef(**i) for i in items[start:end]], next_cursor=str(end) if end < len(items) else None
    )


def _missing(exc: Exception) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


@router.get("/{dataset_id}", response_model=DatasetSummary)
async def get_dataset(
    dataset_id: str, request: Request, controller: DatasetController = Depends(get_dataset_controller)
) -> dict[str, Any]:
    """One dataset with its item and class counts and its current (newest) version."""
    try:
        return await controller.summary(dataset_id, current_project(request))
    except DatasetError as exc:
        raise _missing(exc) from exc


@router.get("/{dataset_id}/statistics", response_model=DatasetStatistics)
async def get_dataset_statistics(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """Class balance and image size and brightness summaries of one version."""
    try:
        return await controller.statistics(dataset_id, current_project(request), version)
    except DatasetError as exc:
        raise _missing(exc) from exc


@router.get("/{dataset_id}/profile", response_model=DatasetProfile)
async def get_dataset_profile(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """What a table, time series or text version holds: column types, missing values, distributions, correlations,
    time structure or text lengths, and with a target column its balance, baseline score and leakage suspects."""
    try:
        return await controller.profile(dataset_id, current_project(request), version)
    except DatasetError as exc:
        raise _missing(exc) from exc
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{dataset_id}/eda", response_model=DatasetEda)
async def get_dataset_eda(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """Suggested charts for exploring one version, chosen by what it holds (tables: missing values, distributions,
    box plots, class balance and the strongest pair; time series; text; images), as generic chart specs."""
    try:
        return await controller.eda(dataset_id, current_project(request), version)
    except DatasetError as exc:
        raise _missing(exc) from exc
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{dataset_id}/columns", response_model=DataInputColumns)
async def get_dataset_columns(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """The columns of a table or time series version (name, type, missing, common values), for a stage's column
    pickers; a light read of the first rows, unlike the profile."""
    try:
        return await controller.columns(dataset_id, current_project(request), version)
    except DatasetError as exc:
        raise _missing(exc) from exc
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{dataset_id}/rows", response_model=DatasetRows)
async def get_dataset_rows(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    limit: int = Query(200, ge=1, le=500, description="how many of the first rows"),
    variant: Variant | None = Query(None, description=VARIANT_HELP),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """The first rows of a table or time series version, for the explorer's sortable table view."""
    try:
        return await controller.rows(dataset_id, current_project(request), version, limit, variant)
    except DatasetError as exc:
        raise _missing(exc) from exc
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.put("/{dataset_id}/target", response_model=TargetSetting)
async def set_dataset_target(
    dataset_id: str,
    body: TargetSetting,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> TargetSetting:
    """Choose the column a model should predict (``column: null`` clears it). Statistics then show its class balance or
    distribution, a baseline score, feature importance and leakage suspects."""
    try:
        saved = await controller.set_target(dataset_id, current_project(request), version, body.column, body.task)
    except DatasetError as exc:
        raise _missing(exc) from exc
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return TargetSetting(**saved) if saved else TargetSetting(column=None, task="auto")


@router.get("/{dataset_id}/quality", response_model=list[DatasetQualityCheck])
async def get_dataset_quality(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None),
    controller: DatasetController = Depends(get_dataset_controller),
) -> list[dict[str, Any]]:
    """The quality checks that can be computed exactly for the version's kind."""
    try:
        return await controller.quality(dataset_id, current_project(request), version)
    except DatasetError as exc:
        raise _missing(exc) from exc


@router.get("/{dataset_id}/quality/{check_id}/items", response_model=Page[DatasetSampleRef])
async def get_quality_items(
    dataset_id: str,
    check_id: str,
    request: Request,
    version: str | None = Query(None),
    limit: int = Query(DEFAULT_ITEM_PAGE, ge=1, le=MAX_PAGE),
    cursor: str | None = Query(None),
    controller: DatasetController = Depends(get_dataset_controller),
) -> Page[DatasetSampleRef]:
    """The samples behind a check (exact duplicates, unreadable files)."""
    try:
        items = await controller.quality_items(dataset_id, current_project(request), check_id, version)
    except DatasetError as exc:
        raise _missing(exc) from exc
    return _page(items, cursor, limit)


@router.get("/{dataset_id}/versions", response_model=list[DatasetVersion])
async def get_dataset_versions(
    dataset_id: str, request: Request, controller: DatasetController = Depends(get_dataset_controller)
) -> list[dict[str, Any]]:
    """Versions of the dataset (uploads of the same file name in the project), newest first."""
    try:
        return await controller.versions(dataset_id, current_project(request))
    except DatasetError as exc:
        raise _missing(exc) from exc


@router.get("/{dataset_id}/samples", response_model=Page[DatasetSampleRef])
async def get_dataset_samples(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None),
    label: str | None = Query(None, description="class name filter"),
    variant: Variant | None = Query(None, description=VARIANT_HELP),
    limit: int = Query(DEFAULT_SAMPLE_PAGE, ge=1, le=MAX_PAGE),
    cursor: str | None = Query(None),
    controller: DatasetController = Depends(get_dataset_controller),
) -> Page[DatasetSampleRef]:
    """Samples of a version (images of an image folder, else its files), optionally of one label."""
    try:
        items = await controller.samples(dataset_id, current_project(request), version, label, variant)
    except DatasetError as exc:
        raise _missing(exc) from exc
    return _page(items, cursor, limit)


@router.get("/{dataset_id}/samples/{sample_id}/content", response_model=None)
async def get_sample_content(
    dataset_id: str,
    sample_id: str,
    request: Request,
    version: str | None = Query(None),
    thumb: int | None = Query(None, ge=1, description="longest side in px; omit for the original"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> Response:
    """The bytes of one sample, or a thumbnail: a PNG of an image, a short loop of a video."""
    try:
        file = await controller.sample_file(dataset_id, current_project(request), sample_id, version)
        if thumb is None:
            return FileResponse(file, filename=file.name)
        data, media_type = await controller.thumbnail(file, thumb)
    except (DatasetError, SampleNotFoundError) as exc:
        raise _missing(exc) from exc
    return Response(content=data, media_type=media_type)


@router.get("/{dataset_id}/episodes", response_model=DatasetEpisodes)
async def get_dataset_episodes(
    dataset_id: str,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    limit: int = Query(DEFAULT_ITEM_PAGE, ge=1, le=MAX_PAGE),
    cursor: str | None = Query(None, pattern=r"^\d{1,9}$"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """The episodes of a dataset of episodes or demonstrations: length, return, whether it ended well, instruction."""
    try:
        return await controller.episodes(dataset_id, current_project(request), version, int(cursor or 0), limit)
    except DatasetError as exc:
        raise _missing(exc) from exc


@router.get("/{dataset_id}/episodes/{episode}", response_model=DatasetEpisode)
async def get_dataset_episode(
    dataset_id: str,
    episode: int,
    request: Request,
    version: str | None = Query(None, description="version id; default the version dataset_id names"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """One episode to replay: each step's action, reward, observation and picture."""
    try:
        return await controller.episode(dataset_id, current_project(request), version, episode)
    except DatasetError as exc:
        raise _missing(exc) from exc


@router.get("/{dataset_id}/episodes/{episode}/frames/{step}", response_class=Response)
async def get_episode_frame(
    dataset_id: str,
    episode: int,
    step: int,
    request: Request,
    controller: DatasetController = Depends(get_dataset_controller),
) -> Response:
    """The picture of one step, as a PNG: what every camera saw, side by side."""
    try:
        data = await controller.episode_frame(dataset_id, current_project(request), episode, step)
    except DatasetError as exc:
        raise _missing(exc) from exc
    return Response(content=data, media_type="image/png")


@router.get("/{dataset_id}/versions/{version}/diff", response_model=DatasetVersionDiff, response_model_by_alias=True)
async def get_version_diff(
    dataset_id: str,
    version: str,
    request: Request,
    against: str | None = Query(None, description="version id; default the parent version"),
    controller: DatasetController = Depends(get_dataset_controller),
) -> dict[str, Any]:
    """Rows (records, or files of a folder) added, removed and changed, and column changes, against another
    version."""
    try:
        return await controller.version_diff(dataset_id, current_project(request), version, against)
    except DatasetError as exc:
        raise _missing(exc) from exc
