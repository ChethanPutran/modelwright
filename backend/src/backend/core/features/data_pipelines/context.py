"""The ``RunContext`` of a preview or build in one project: dataset ids and literal paths a source may read, and the
checkpoint (a time limit for previews; pause and stop for builds)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.datasets.store import DatasetError, DatasetStore, safe_filename
from backend.core.features.data_pipelines.rows import RunContext, RunStopped, StepError
from backend.core.pipeline.engine.artifact_resolver import (
    ArtifactResolutionError,
    check_input_path,
    check_input_project,
)
from backend.core.tenancy.projects import project_of

PAUSE_POLL_SECONDS = 0.5


def make_context(
    project_id: str,
    datasets: DatasetStore,
    checkpoint: Callable[[], None],
    sample_rows: int | None,
    generators: dict[str, dict[str, Any]] | None = None,
    work_dir: Path | None = None,
    secrets: dict[str, str] | None = None,
    secret_errors: dict[str, str] | None = None,
    progress: Callable[[str, float, str], None] | None = None,
    columns_only: bool = False,
) -> RunContext:
    """A context whose sources read only this project's datasets, outputs and the folders steps may read (ISS-0027,
    ISS-0416)."""

    def dataset_path(dataset_id: str) -> Path:
        try:
            meta = datasets.get(dataset_id)
        except (DatasetError, OSError, ValueError) as exc:
            raise StepError(f"No dataset {dataset_id!r} in this project", field="dataset_id") from exc
        if project_of(meta) != project_id:
            raise StepError(f"No dataset {dataset_id!r} in this project", field="dataset_id")
        return Path(meta["path"])

    def check_path(value: str) -> Path:
        from backend.core.platform.config import settings

        path = Path(value).expanduser()
        resolved = (path if path.is_absolute() else Path(settings.RUNTIME_PATH) / path).resolve()
        try:
            check_input_path(str(resolved), "path")
            check_input_project(str(resolved), "path", project_id)  # another project's outputs (ISS-0416)
        except ArtifactResolutionError as exc:
            raise StepError(str(exc), field="path") from exc
        owner = datasets.find_by_path(str(resolved))
        if owner is not None and project_of(owner) != project_id:
            raise StepError(f"{value} belongs to a dataset of another project", field="path")
        if not resolved.exists():
            raise StepError(f"{value} does not exist", field="path")
        return resolved

    context = RunContext(
        project_id=project_id,
        dataset_path=dataset_path,
        check_path=check_path,
        checkpoint=checkpoint,
        sample_rows=sample_rows,
        generators=generators or {},
        work_dir=work_dir,
        secrets=secrets or {},
        secret_errors=secret_errors or {},
        cache_dir=generation_cache_dir(project_id),
        columns_only=columns_only,
    )
    if progress is not None:
        context.progress = progress
    return context


def generation_cache_dir(project_id: str) -> Path:
    """Where model answers of the project's generators are cached (``var/cache/data_generation/<project>``)."""
    from backend.core.platform.config import settings

    return Path(settings.RUNTIME_PATH) / "cache" / "data_generation" / safe_filename(project_id)


def control_checkpoint(control: Callable[[], str | None]) -> Callable[[], None]:
    """A checkpoint for a build step: waits while the step is paused, raises RunStopped when it is stopped."""

    def check() -> None:
        state = control()
        while state == "paused":
            time.sleep(PAUSE_POLL_SECONDS)
            state = control()
        if state == "stopped":
            raise RunStopped("The build was stopped; no dataset version was written")

    return check
