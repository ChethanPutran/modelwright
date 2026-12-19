"""Data sources (d21 "DataSources", D22 §3.2): the provider catalog, the project's storage connections with a live
status check, and the Hugging Face Hub (search, details, import into ``core/engines/datasets``).

Modules: ``models`` (tables, errors), ``store`` (persistence), ``providers`` (static catalog and filters), ``hub``
(the Hub's HTTP APIs), ``connections`` (status checks), ``importer`` (the import job), ``image_folder`` (image columns written as an image
folder) and ``service``.
"""

from backend.core.features.data_sources.models import (
    DataSourceError,
    DataSourceNotFoundError,
    HubUnreachableError,
    ProviderUnavailableError,
)
from backend.core.features.data_sources.service import DataSourceService, HttpFactory, SecretReader
from backend.core.features.data_sources.store import DataSourceStore, get_data_source_store, reset_data_source_store

__all__ = [
    "DataSourceError",
    "DataSourceNotFoundError",
    "DataSourceService",
    "DataSourceStore",
    "HttpFactory",
    "HubUnreachableError",
    "ProviderUnavailableError",
    "SecretReader",
    "get_data_source_store",
    "reset_data_source_store",
]
