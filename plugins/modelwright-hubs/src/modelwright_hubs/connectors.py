"""The Kaggle and OpenML connectors (``DatasetConnector`` of the platform's Data sources screen).

The vendor SDK is imported only when a connector is made, so tests pass fakes. Kaggle's credentials come from a project
secret (``USERNAME:API_KEY``) that the platform reads and passes on; OpenML needs none.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from backend.core.features.data_sources.connectors import Check, DatasetHub, dataset_details, search_result
from backend.core.features.data_sources.models import DataSourceError, DataSourceNotFoundError, ProviderUnavailableError

KAGGLE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
OPENML_REF_RE = re.compile(r"^[0-9]{1,9}$")
MAX_OPENML_LISTED = 2000


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class KaggleConnector:
    """Kaggle datasets through the ``kaggle`` SDK's ``KaggleApi`` (``api`` replaces it in tests)."""

    def __init__(self, api: Any) -> None:
        self.api = api

    def check_ref(self, ref: str) -> str:
        ref = (ref or "").strip()
        if not KAGGLE_REF_RE.match(ref) or ".." in ref:
            raise DataSourceError(f"{ref!r} is not a Kaggle dataset ('owner/dataset-name')")
        return ref

    def search(self, q: str, limit: int) -> list[dict[str, Any]]:
        listed = self.api.dataset_list(search=q or None, page=1)
        return [
            search_result(
                str(d.ref),
                getattr(d, "subtitle", None) or getattr(d, "title", ""),
                _int(getattr(d, "download_count", None)),
                _int(getattr(d, "total_bytes", None)),
                getattr(d, "license_name", None),
            )
            for d in list(listed)[:limit]
        ]

    def details(self, ref: str) -> dict[str, Any]:
        ref = self.check_ref(ref)
        files = getattr(self.api.dataset_list_files(ref), "files", None) or []
        size = sum(_int(getattr(f, "total_bytes", None)) or 0 for f in files) or None
        columns = [{"name": str(f.name), "type": "file"} for f in files[:50]]
        return dataset_details(ref, None, columns, size, None)

    def fetch(self, ref: str, dest: Path, scratch: Path, check: Check) -> dict[str, Any]:
        ref = self.check_ref(ref)
        files = getattr(self.api.dataset_list_files(ref), "files", None) or []
        total = sum(_int(getattr(f, "total_bytes", None)) or 0 for f in files)
        check(total)  # the listed size alone may already be over the cap
        dest.mkdir(parents=True, exist_ok=True)
        self.api.dataset_download_files(ref, path=str(dest), unzip=True, quiet=True)
        check(sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()))
        return {"files": len(files)}


class OpenMLConnector:
    """OpenML datasets through the ``openml`` module (``api`` replaces it in tests); each is written as one Parquet
    table (features and the default target)."""

    def __init__(self, api: Any) -> None:
        self.api = api

    def check_ref(self, ref: str) -> str:
        ref = (ref or "").strip()
        if not OPENML_REF_RE.match(ref):
            raise DataSourceError(f"{ref!r} is not an OpenML dataset id (a number)")
        return ref

    def search(self, q: str, limit: int) -> list[dict[str, Any]]:
        table = self.api.datasets.list_datasets(output_format="dataframe", size=MAX_OPENML_LISTED, status="active")
        if q:
            table = table[table["name"].str.contains(q, case=False, regex=False, na=False)]
        out = []
        for _, row in table.head(limit).iterrows():
            rows = _int(row.get("NumberOfInstances"))
            features = _int(row.get("NumberOfFeatures"))
            note = f"{rows or '?'} rows, {features or '?'} columns"
            out.append(search_result(str(int(row["did"])), f"{row['name']}: {note}", None, None, None))
        return out

    def _dataset(self, ref: str) -> Any:
        try:
            return self.api.datasets.get_dataset(int(self.check_ref(ref)), download_data=False)
        except DataSourceError:
            raise
        except Exception as exc:  # the SDK raises its own server and network errors
            raise DataSourceNotFoundError(f"OpenML has no dataset {ref}: {exc}") from exc

    def details(self, ref: str) -> dict[str, Any]:
        dataset = self._dataset(ref)
        features = getattr(dataset, "features", None) or {}
        columns = [{"name": str(f.name), "type": str(f.data_type)} for f in features.values()]
        return dataset_details(self.check_ref(ref), None, columns, None, getattr(dataset, "licence", None))

    def fetch(self, ref: str, dest: Path, scratch: Path, check: Check) -> dict[str, Any]:
        dataset = self._dataset(ref)
        target = getattr(dataset, "default_target_attribute", None)
        frame, *_ = dataset.get_data(dataset_format="dataframe", target=None)
        folder = dest / "train"
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "data.parquet")
        check((folder / "data.parquet").stat().st_size)
        return {"rows": len(frame), "target": target, "dataset_name": getattr(dataset, "name", None)}


def _kaggle_api(credentials: str | None) -> Any:
    user, sep, key = (credentials or "").partition(":")
    if not sep or not user or not key:
        raise DataSourceError("Kaggle needs a project secret named in token_secret, with the value USERNAME:API_KEY")
    os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = user, key
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise ProviderUnavailableError("The kaggle package is not installed on the server") from exc
    api = KaggleApi()
    api.authenticate()
    return api


def _openml_module() -> Any:
    try:
        import openml
    except ImportError as exc:
        raise ProviderUnavailableError("The openml package is not installed on the server") from exc
    return openml


HUBS = (
    DatasetHub(
        "kaggle",
        "Kaggle",
        "Kg",
        "#20BEFF",
        lambda credentials: KaggleConnector(_kaggle_api(credentials)),
        needs_secret=True,
        note="Needs a secret USERNAME:API_KEY",
    ),
    DatasetHub("openml", "OpenML", "OM", "#1E90FF", lambda credentials: OpenMLConnector(_openml_module())),
)
