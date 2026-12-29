"""Route dependencies of the data screens (labeling, data sources): the dataset store, the data job starter (the
orchestrator, ISS-0200) and the services built on them. Tests replace them with ``app.dependency_overrides``."""

from __future__ import annotations

from fastapi import Depends, HTTPException, status

from backend.controllers.data_jobs_controller import DataJobsController
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_sources import DataSourceService, get_data_source_store
from backend.core.features.labeling import LABELING, LabelingService, get_labeling_store
from backend.core.platform.config import settings
from backend.core.platform.features import FeatureUnavailableError, get_feature
from backend.core.platform.job_progress import JobStarter


def get_data_jobs() -> JobStarter:
    """Starts Hub imports and labeling jobs as one-step orchestrator runs."""
    from backend.dependencies.controller import get_orchestrator

    return DataJobsController(get_orchestrator())


def get_dataset_store() -> DatasetStore:
    return DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)


def get_labeling_service(
    datasets: DatasetStore = Depends(get_dataset_store), jobs: JobStarter = Depends(get_data_jobs)
) -> LabelingService:
    """The labeling plugin's service; 501 naming the plugin when it is not installed."""
    try:
        feature = get_feature(LABELING)
    except FeatureUnavailableError as exc:
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, str(exc)) from exc
    service: LabelingService = feature.service(get_labeling_store(), datasets, jobs)
    return service


def get_data_source_service(
    datasets: DatasetStore = Depends(get_dataset_store), jobs: JobStarter = Depends(get_data_jobs)
) -> DataSourceService:
    return DataSourceService(get_data_source_store(), datasets, jobs)
