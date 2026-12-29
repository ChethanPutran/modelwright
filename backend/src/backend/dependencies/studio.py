"""Route dependencies of the studio and home screens: model import, automations and sample projects.

Each getter builds its service once over the current stores; tests replace them with ``app.dependency_overrides``.
"""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_import import (
    ImportJobs,
    ModelImportService,
    PoliteModelFiles,
    get_import_analysis_store,
)
from backend.core.features.automations import AUTOMATIONS, AutomationService, get_automation_store
from backend.core.features.samples import SampleProjects
from backend.core.platform.config import settings
from backend.core.platform.features import Feature
from backend.core.tenancy.projects import DEFAULT_PROJECT
from backend.dependencies.features import require_feature

_services: dict[str, Any] = {}


async def _save_job(record: dict[str, Any]) -> None:
    """Record a job in the run store, so GET /jobs/{job_id} reports it."""
    from backend.dependencies.controller import get_orchestrator

    store = get_orchestrator().run_store
    if store is not None:
        await store.save_jobs([{**record, "project_id": record.get("project_id") or DEFAULT_PROJECT}])


def get_model_import_service() -> ModelImportService:
    """The model import service over the Model Studio graph store and the analysis table."""
    from backend.api.routes.model_studio import get_model_studio_controller

    graphs = get_model_studio_controller().store
    analyses = get_import_analysis_store()
    service = _services.get("model_import")
    if service is None or service.graphs is not graphs or service.analyses is not analyses:
        files = PoliteModelFiles()
        jobs = ImportJobs(files, graphs, _save_job, settings.TEMP_PATH / "model_imports")
        service = ModelImportService(files, graphs, analyses, jobs)
        _services["model_import"] = service
    return service


def get_sample_projects() -> SampleProjects:
    """The sample-project service over the identity, dataset, graph and saved-pipeline stores."""
    from backend.api.routes.model_studio import get_model_studio_controller
    from backend.core.engines.datasets.store import DatasetStore
    from backend.core.features.workspace.store import get_workspace_store
    from backend.core.tenancy.identity.store import get_identity_store

    datasets = DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)
    return SampleProjects(get_identity_store(), datasets, get_model_studio_controller().store, get_workspace_store())


def make_automation_service(feature: Feature) -> AutomationService:
    """The plugin's service over the automation tables and the running server's platform."""
    from backend.controllers.automation_platform import AutomationPlatform
    from backend.core.engines.datasets.store import DatasetStore
    from backend.dependencies.controller import get_orchestrator

    datasets = DatasetStore(settings.DATA_STORAGE_PATH / "uploads", settings.MAX_UPLOAD_MB * 2**20)
    service: AutomationService = feature.service(
        get_automation_store(), AutomationPlatform(get_orchestrator(), datasets)
    )
    return service


def get_automation_service() -> AutomationService:
    """The automations plugin's service; 501 naming the plugin when it is not installed."""
    return make_automation_service(require_feature(AUTOMATIONS))
