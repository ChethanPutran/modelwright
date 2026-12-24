"""Data-source contracts (d21 "DataSources"): providers, storage connections, Hub filters, search, details and
import. Served by ``api/routes/data_sources.py``."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


class DataSourceProvider(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "huggingface",
        "name": "Hugging Face Hub",
        "badge": "HF",
        "badge_color": "#E0A100",
        "kind": "hub",
        "status": "available",
        "note": None,
        "result_types": ["datasets", "models"],
        "sort_options": [
            {"value": "downloads", "label": "Most downloaded"},
            {"value": "updated", "label": "Recently updated"},
            {"value": "likes", "label": "Most liked"},
        ],
    }
    id: str = Field(description="e.g. 'huggingface'")
    name: str
    badge: str = Field(description="short text for the icon, e.g. 'HF'")
    badge_color: str | None = Field(None, description="Brand colour of the badge (#RRGGBB)")
    kind: Literal["hub", "storage"]
    status: Literal["available", "coming_soon", "plugin"]
    note: str | None = Field(None)
    result_types: list[Literal["datasets", "models"]] = Field(description="hubs only")
    sort_options: list[DataSourceProviderSortOptionsItem] = Field(description="hubs only")
    needs_secret: bool = Field(False, description="searching needs a project secret with the hub's credentials (Kaggle)")


class DataSourceProviderSortOptionsItem(Contract):
    value: str
    label: str


class HubFilter(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "task_categories:image-classification",
        "label": "Image classification",
        "group": "Task",
        "suggested": True,
    }
    id: str = Field(description="e.g. 'task_categories:image-classification'")
    label: str
    group: str = Field(description="e.g. 'Task', 'Domain', 'License'")
    suggested: bool = Field(description="pre-selected")


class HubImportRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "ref": "eye-research/aptos-2019-blindness",
        "config": "default",
        "splits": ["train"],
        "dataset_id": None,
        "name": "aptos-2019",
        "token_secret": None,
    }
    ref: str
    config: str | None = Field(None)
    splits: list[str] = Field(description="empty = all")
    dataset_id: str | None = Field(None, description="add as a new version of this dataset; null = new dataset")
    name: str | None = Field(None, description="new dataset name")
    token_secret: str | None = Field(
        None,
        description="name of a project secret holding a Hugging Face access token, for gated or private datasets, "
        "or the Kaggle login USERNAME:API_KEY "
        "(the secret must be allowed for the data_collection stage)",
    )
    caption_column: str | None = Field(
        None,
        description="import the image column with this text column (a string or a list of strings) as an "
        "image-text dataset of (image, caption) pairs instead of a labelled image folder",
    )
    accept_license: bool = Field(
        False,
        description="an image-text import of a dataset whose licence is not clearly open (none stated, "
        "non-commercial, restricted) needs this to be true",
    )


class HubItemDetails(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "ref": "eye-research/aptos-2019-blindness",
        "configs": [{"name": "default", "splits": [{"name": "train", "rows": 3662}, {"name": "test", "rows": 1928}]}],
        "columns": [{"name": "image", "type": "Image"}, {"name": "label", "type": "ClassLabel"}],
        "size_bytes": 10200547328,
        "license": "CC BY 4.0",
        "gated": False,
        "has_remote_code": False,
    }
    ref: str
    configs: list[HubItemDetailsConfigsItem]
    columns: list[HubItemDetailsColumnsItem]
    size_bytes: int | None = Field(None)
    license: str | None = Field(None)
    gated: bool
    has_remote_code: bool


class HubItemDetailsColumnsItem(Contract):
    name: str
    type_: str = Field(alias="type")


class HubItemDetailsConfigsItem(Contract):
    name: str
    splits: list[HubItemDetailsConfigsItemSplitsItem]


class HubItemDetailsConfigsItemSplitsItem(Contract):
    name: str
    rows: int | None = Field(None)


class HubSearchPage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "items": [],
        "next_cursor": None,
        "total": None,
        "query": "diabetic retinopathy",
    }
    items: list[HubSearchResult]
    query: str | None = Field(None, description="The search text these results answer; the search box shows it")
    next_cursor: str | None = Field(None)
    total: int | None = Field(None, description="'23 results'; null when the hub does not count results (Hugging Face)")


class HubSearchResult(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "ref": "opthal/eyepacs-subset-10k",
        "description": "10,000 graded images, train and test splits.",
        "downloads": 9100,
        "size_bytes": 3650722201,
        "license": "CC BY-NC 4.0",
        "assessment": {"level": "warning", "text": "Non-commercial"},
        "imported": None,
    }
    ref: str
    description: str
    downloads: int | None = Field(None, description="null for a private copy")
    size_bytes: int | None = Field(None)
    license: str | None = Field(None)
    assessment: HubSearchResultAssessment
    imported: HubSearchResultImported | None = Field(None, description="action becomes Open")


class HubSearchResultAssessment(Contract):
    level: Literal["good", "warning", "neutral"]
    text: str


class HubSearchResultImported(Contract):
    dataset_id: str
    version: str
    imported_at: datetime


class StorageConnection(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "sc_7d1e0a4b9c2f3e18",
        "provider_id": "s3",
        "uri": "s3://retina-raw",
        "display_uri": "s3://retina-raw",
        "access": "read_only",
        "status": "connected",
        "detail": None,
        "status_note": "read only",
        "secret_name": "RETINA_S3_KEYS",
        "browsable": True,
    }
    id: str
    provider_id: str = Field(description="e.g. 's3', 'local'")
    uri: str = Field(description="e.g. 's3://retina-raw'")
    display_uri: str = Field(description="The uri as the screen shows it: a local folder relative to the application root")
    access: Literal["read_only", "read_write"]
    status: Literal["connected", "error"]
    detail: str | None = Field(None, description="error text")
    status_note: str | None = Field(None, description="What follows 'Connected ·' ('read only', 'local folder')")
    secret_name: str | None = Field(None, description="The project secret holding the credentials (its value is never returned)")
    browsable: bool = Field(False, description="Whether its folders can be browsed and its files imported as a dataset")


class StorageConnectionCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "provider_id": "s3",
        "uri": "s3://retina-raw/fundus",
        "access": "read_only",
        "secret_name": "RETINA_S3_KEYS",
    }
    provider_id: str = Field(description="a storage provider of GET /data-sources/providers ('s3', 'local')")
    uri: str = Field(min_length=1, max_length=1000, description="'s3://bucket/prefix' or an absolute folder")
    access: Literal["read_only", "read_write"] = "read_only"
    secret_name: str | None = Field(
        None, max_length=128, description="S3 only: a project secret 'ACCESS_KEY_ID:SECRET_ACCESS_KEY' (by name)"
    )


class StorageConnectionUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"access": "read_write"}
    provider_id: str | None = None
    uri: str | None = Field(None, min_length=1, max_length=1000)
    access: Literal["read_only", "read_write"] | None = None
    secret_name: str | None = Field(None, max_length=128, description="null removes the secret")


def _provider(pid: str, name: str, badge: str, color: str, kind: str, status: str) -> dict[str, Any]:
    hub = kind == "hub"
    return {
        "id": pid,
        "name": name,
        "badge": badge,
        "badge_color": color,
        "kind": kind,
        "status": status,
        "note": None if status == "available" else "Not built yet",
        "result_types": ["datasets", "models"] if hub else [],
        "sort_options": [
            {"value": "downloads", "label": "Most downloaded"},
            {"value": "updated", "label": "Recently updated"},
            {"value": "likes", "label": "Most liked"},
        ]
        if hub and status == "available"
        else [],
    }


# Public hubs and storage kinds (GET /data-sources/providers).
DATA_SOURCE_PROVIDERS_EXAMPLE = [
    _provider("huggingface", "Hugging Face Hub", "HF", "#E0A100", "hub", "available"),
    _provider("kaggle", "Kaggle", "Kg", "#20BEFF", "hub", "coming_soon"),
    _provider("zenodo", "Zenodo", "Zn", "#636366", "hub", "coming_soon"),
    _provider("s3", "Amazon S3", "S3", "#E07A00", "storage", "available"),
    _provider("local", "Local folder", "Lo", "#636366", "storage", "available"),
    _provider("gcs", "Google Cloud Storage", "GC", "#4285F4", "storage", "coming_soon"),
]

# The project's storage connections (GET /data-sources/connections).
STORAGE_CONNECTIONS_EXAMPLE = [
    {
        "id": "sc_7d1e0a4b9c2f3e18",
        "provider_id": "s3",
        "uri": "s3://retina-raw",
        "access": "read_only",
        "status": "connected",
        "detail": None,
        "status_note": "read only",
        "secret_name": "RETINA_S3_KEYS",
        "browsable": True,
    },
    {
        "id": "sc_2b8f6c1a0e9d4a57",
        "provider_id": "local",
        "uri": "~/data/fundus",
        "access": "read_write",
        "status": "connected",
        "detail": None,
        "status_note": "local folder",
        "secret_name": None,
        "browsable": True,
    },
]


def _chip(fid: str, label: str, group: str, suggested: bool) -> dict[str, Any]:
    return {"id": fid, "label": label, "group": group, "suggested": suggested}


# Filter chips (GET /data-sources/{provider_id}/filters): suggested ones match the kinds of data the project holds.
HUB_FILTERS_EXAMPLE = [
    _chip("task_categories:image-classification", "Image classification", "Task", True),
    _chip("modality:image", "Images", "Modality", True),
    _chip("size_categories:1K<n<10K", "1K–10K rows", "Size", False),
    _chip("license:cc-by-4.0", "CC BY 4.0", "License", False),
]


def _hit(ref: str, text: str, downloads: int | None, size: int, lic: str, level: str, note: str) -> dict[str, Any]:
    return {
        "ref": ref,
        "description": text,
        "downloads": downloads,
        "size_bytes": size,
        "license": lic,
        "assessment": {"level": level, "text": note},
        "imported": None,
    }


_GB = 1024**3


# The first page of results for 'diabetic retinopathy' (GET /data-sources/{provider_id}/search).
HUB_SEARCH_EXAMPLE = {
    "query": "diabetic retinopathy",
    "items": [
        _hit(
            "eye-research/aptos-2019-blindness",
            "APTOS fundus photographs graded 0–4 for diabetic retinopathy.",
            48200,
            int(9.5 * _GB),
            "CC BY 4.0",
            "good",
            "Same 5 grades as this project",
        ),
        _hit(
            "retina-lab/messidor-2",
            "1,748 images with DR grades and macular edema labels.",
            12900,
            int(2.1 * _GB),
            "Research only",
            "warning",
            "Licence limits commercial use",
        ),
        _hit(
            "opthal/eyepacs-subset-10k",
            "10,000 graded images, train and test splits.",
            9100,
            int(3.4 * _GB),
            "CC BY-NC 4.0",
            "warning",
            "Non-commercial",
        ),
        _hit(
            "clinic-ai/idrid",
            "Grades plus lesion segmentation masks.",
            6400,
            int(0.9 * _GB),
            "CC BY 4.0",
            "neutral",
            "Extra masks ignored",
        ),
        _hit(
            "vision-hub/dr-synthetic-50k",
            "GAN-generated fundus images with grades.",
            2200,
            int(6.8 * _GB),
            "MIT",
            "warning",
            "Synthetic data",
        ),
        {
            **_hit(
                "fundus-2025 (this project)",
                "Already imported as fundus-2025 v1.",
                None,
                int(4.1 * _GB),
                "Private",
                "good",
                "Imported 2 Dec",
            ),
            "imported": {"dataset_id": "ds_8f21", "version": "v1", "imported_at": "2026-12-02T10:00:00Z"},
        },
    ],
    "next_cursor": "20",
    "total": None,
}


DataSourceProvider.model_rebuild()
DataSourceProviderSortOptionsItem.model_rebuild()
HubFilter.model_rebuild()
HubImportRequest.model_rebuild()
HubItemDetails.model_rebuild()
HubItemDetailsColumnsItem.model_rebuild()
HubItemDetailsConfigsItem.model_rebuild()
HubItemDetailsConfigsItemSplitsItem.model_rebuild()
HubSearchPage.model_rebuild()
HubSearchResult.model_rebuild()
HubSearchResultAssessment.model_rebuild()
HubSearchResultImported.model_rebuild()
StorageConnection.model_rebuild()


class StorageEntry(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "train",
        "path": "my-data/train",
        "kind": "folder",
        "size_bytes": None,
        "modified_at": None,
    }
    name: str = Field(description="the file or folder name")
    path: str = Field(description="relative to the connection's root; send it back to open or import")
    kind: Literal["folder", "file"]
    size_bytes: int | None = Field(None, description="files only")
    modified_at: datetime | None = Field(None, description="files only")


class StorageListing(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "connection_id": "sc_1a2b3c",
        "root": "s3://modelwright/my-data",
        "path": "train",
        "entries": [
            StorageEntry.EXAMPLE,
            {
                "name": "labels.csv",
                "path": "train/labels.csv",
                "kind": "file",
                "size_bytes": 20480,
                "modified_at": "2026-12-20T10:15:00Z",
            },
        ],
        "next_cursor": None,
    }
    connection_id: str
    root: str = Field(description="the connection's URI")
    path: str = Field(description="the folder listed; empty is the root")
    entries: list[StorageEntry] = Field(description="folders, then files, of this page")
    next_cursor: str | None = Field(None, description="send as `cursor` for the next page; null at the end")


class StorageImportRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "paths": ["train", "labels.csv"],
        "dataset_id": None,
        "name": "retina-raw",
    }
    paths: list[str] = Field(
        min_length=1, max_length=500, description="files and folders picked, relative to the connection's root"
    )
    dataset_id: str | None = Field(None, description="add as a new version of this dataset; null = new dataset")
    name: str | None = Field(None, description="new dataset name; default is the connection's last folder")
