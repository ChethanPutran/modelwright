"""Route dependencies of the Generators screen: the service over its stores (runs start through the data-pipeline
build controller, ``dependencies/data_pipelines.py``)."""

from __future__ import annotations

from pathlib import Path

from backend.core.engines.datasets.store import default_dataset_store
from backend.core.features.data_generators import DataGeneratorService
from backend.core.features.data_pipelines import get_preview_store
from backend.core.features.workspace.store import get_workspace_store


def get_data_generator_service() -> DataGeneratorService:
    from backend.core.platform.config import settings

    return DataGeneratorService(
        get_workspace_store(),
        get_preview_store(),
        default_dataset_store(),
        Path(settings.TEMP_PATH) / "previews",
        Path(settings.RUNTIME_PATH) / "data_generation" / "reports",
    )
