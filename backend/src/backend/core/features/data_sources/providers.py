"""The data-source providers the platform knows, and the search filters of the hubs it implements.

Only what is built is ``available``: the Hugging Face Hub, Kaggle, OpenML and torchvision (search, details,
import; ``connectors.py``) and the storage kinds a connection can be checked for (S3, GCS, Azure Blob, Hugging Face buckets, local). Other hubs and storage services are listed as ``coming_soon``
with a note, so the screen shows them honestly instead of failing when used.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from backend.core.features.data_sources.models import DataSourceNotFoundError, ProviderUnavailableError

if TYPE_CHECKING:
    from backend.core.features.data_sources.connectors import DatasetHub

HUGGINGFACE = "huggingface"
HUB_SORTS = [
    {"value": "downloads", "label": "Most downloaded"},
    {"value": "updated", "label": "Recently updated"},
    {"value": "likes", "label": "Most liked"},
]
# Hubs with their own connector return their results in their own order: one sort choice, so the screen still searches.
CONNECTOR_SORTS = [{"value": "default", "label": "Default order"}]
# Hubs whose search needs the credentials of a project secret (the screen offers a picker of the project's secrets).
SECRET_HUBS = {"kaggle"}
NOT_BUILT = "Not built yet"


def _provider(pid: str, name: str, badge: str, color: str, kind: str, status: str, note: str | None) -> dict[str, Any]:
    hub = kind == "hub"
    return {
        "id": pid,
        "name": name,
        "badge": badge,
        "badge_color": color,
        "kind": kind,
        "status": status,
        "note": note,
        "result_types": ["datasets", "models"] if hub and pid == HUGGINGFACE else ["datasets"] if hub else [],
        "sort_options": HUB_SORTS if pid == HUGGINGFACE and status == "available" else CONNECTOR_SORTS if hub and status == "available" else [],
        "needs_secret": pid in SECRET_HUBS,
    }


PROVIDERS: list[dict[str, Any]] = [
    _provider(HUGGINGFACE, "Hugging Face Hub", "HF", "#E0A100", "hub", "available", None),
    _provider("kaggle", "Kaggle", "Kg", "#20BEFF", "hub", "available", "Needs a secret USERNAME:API_KEY"),
    _provider("openml", "OpenML", "OM", "#1E90FF", "hub", "available", None),
    _provider("torchvision", "torchvision datasets", "Tv", "#EE4C2C", "hub", "available", "Built-in image datasets"),
    _provider("zenodo", "Zenodo", "Zn", "#636366", "hub", "coming_soon", NOT_BUILT),
    _provider("s3", "Amazon S3", "S3", "#E07A00", "storage", "available", None),
    _provider("local", "Local folder", "Lo", "#636366", "storage", "available", None),
    _provider("gcs", "Google Cloud Storage", "GC", "#4285F4", "storage", "available", None),
    _provider("azure", "Azure Blob Storage", "Az", "#0078D4", "storage", "available", None),
    _provider(
        "hf_bucket", "Hugging Face bucket", "HF", "#E0A100", "storage", "available",
        "A private bucket needs a secret holding a Hugging Face token",
    ),
]
CHECKED_STORAGE = {"s3", "local", "gcs", "azure", "hf_bucket"}
BROWSABLE_STORAGE = CHECKED_STORAGE  # storage kinds a connection can be browsed and imported from (storage_browser.py)
# Hubs with their own connector (not the Hugging Face HTTP APIs), and storage kinds whose connection takes a secret.
CONNECTOR_HUBS = {"kaggle", "openml", "torchvision"}
SECRET_STORAGE = {"s3", "gcs", "azure", "hf_bucket"}


def add_hub(found: DatasetHub) -> Callable[[], None]:
    """List a plugin's dataset hub and route its search, details and import to its connector; returns the undo."""
    from backend.core.features.data_sources.connectors import PLUGIN_HUBS

    if any(p["id"] == found.id for p in PROVIDERS):
        raise ValueError(f"data source {found.id!r} is already registered")
    if found.needs_secret:
        SECRET_HUBS.add(found.id)
    PROVIDERS.append(_provider(found.id, found.name, found.badge, found.color, "hub", "available", found.note))
    CONNECTOR_HUBS.add(found.id)
    PLUGIN_HUBS[found.id] = found

    def undo() -> None:
        PLUGIN_HUBS.pop(found.id, None)
        CONNECTOR_HUBS.discard(found.id)
        SECRET_HUBS.discard(found.id)
        PROVIDERS[:] = [p for p in PROVIDERS if p["id"] != found.id]

    return undo


def providers() -> list[dict[str, Any]]:
    """Every provider, hubs first."""
    return [dict(p) for p in PROVIDERS]


def hub(provider_id: str) -> dict[str, Any]:
    """The hub provider ``provider_id``; DataSourceNotFoundError when unknown or not a hub, ProviderUnavailableError
    when it is not built."""
    found = next((p for p in PROVIDERS if p["id"] == provider_id and p["kind"] == "hub"), None)
    if found is None:
        raise DataSourceNotFoundError(f"No hub {provider_id!r}; see GET /data-sources/providers")
    if found["status"] != "available":
        raise ProviderUnavailableError(f"{found['name']} is not available yet")
    return found


# Hugging Face tag filters: (tag, label, group, project modality that makes it suggested).
_HF_FILTERS: list[tuple[str, str, str, str | None]] = [
    ("task_categories:image-classification", "Image classification", "Task", "image"),
    ("task_categories:object-detection", "Object detection", "Task", "image"),
    ("task_categories:text-classification", "Text classification", "Task", "text"),
    ("task_categories:text-generation", "Text generation", "Task", "text"),
    ("task_categories:tabular-classification", "Tabular classification", "Task", "table"),
    ("modality:image", "Images", "Modality", "image"),
    ("modality:text", "Text", "Modality", "text"),
    ("modality:tabular", "Tabular", "Modality", "table"),
    ("size_categories:n<1K", "< 1K rows", "Size", None),
    ("size_categories:1K<n<10K", "1K–10K rows", "Size", None),
    ("size_categories:10K<n<100K", "10K–100K rows", "Size", None),
    ("license:cc-by-4.0", "CC BY 4.0", "License", None),
    ("license:mit", "MIT", "License", None),
    ("license:apache-2.0", "Apache 2.0", "License", None),
]
_HF_MODEL_FILTERS: list[tuple[str, str, str, str | None]] = [
    ("image-classification", "Image classification", "Task", "image"),
    ("text-classification", "Text classification", "Task", "text"),
    ("text-generation", "Text generation", "Task", "text"),
    ("license:mit", "MIT", "License", None),
    ("license:apache-2.0", "Apache 2.0", "License", None),
]


def filters(provider_id: str, result_type: str, modalities: set[str]) -> list[dict[str, Any]]:
    """``HubFilter`` chips; a chip is suggested when the project already holds data of its modality."""
    hub(provider_id)
    if provider_id != HUGGINGFACE:
        return []
    table = _HF_MODEL_FILTERS if result_type == "models" else _HF_FILTERS
    return [
        {"id": tag, "label": label, "group": group, "suggested": modality is not None and modality in modalities}
        for tag, label, group, modality in table
    ]


def filter_ids(provider_id: str, result_type: str) -> set[str]:
    return {f["id"] for f in filters(provider_id, result_type, set())}
