"""Dataset hubs other than Hugging Face: Kaggle, OpenML and the torchvision built-in datasets.

Each is a ``DatasetConnector``: blocking ``search``, ``details`` and ``fetch`` (call them in a thread). The vendor SDK
is imported only when a connector is made without an injected client, so the platform runs without the SDKs and tests
pass fakes. Credentials never live here: Kaggle's come from a project secret (``USERNAME:KEY``) that the service reads
and passes to ``make_connector``; OpenML and torchvision need none.

``fetch`` writes the dataset into the folder it is given (the importer stores that folder as a dataset) and calls
``check(done_bytes)`` as it goes: ``check`` enforces the size cap and the job's stop.
"""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from backend.core.features.data_sources.models import DataSourceError, DataSourceNotFoundError, ProviderUnavailableError

logger = logging.getLogger(__name__)

KAGGLE, OPENML, TORCHVISION = "kaggle", "openml", "torchvision"
KAGGLE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
OPENML_REF_RE = re.compile(r"^[0-9]{1,9}$")
MAX_OPENML_LISTED = 2000
MAX_DESCRIPTION_CHARS = 300
Check = Callable[[int], None]


class DatasetConnector(Protocol):
    """What the service needs of a non-Hugging-Face dataset hub."""

    def check_ref(self, ref: str) -> str: ...

    def search(self, q: str, limit: int) -> list[dict[str, Any]]: ...

    def details(self, ref: str) -> dict[str, Any]: ...

    def fetch(self, ref: str, dest: Path, scratch: Path, check: Check) -> dict[str, Any]:
        """Write the dataset under ``dest``; returns what to record in its provenance."""
        ...


def _result(
    ref: str, description: str, downloads: int | None, size: int | None, license_id: str | None
) -> dict[str, Any]:
    from backend.core.features.data_sources.hub import assessment

    text = " ".join(str(description or "").split())
    if len(text) > MAX_DESCRIPTION_CHARS:
        text = text[: MAX_DESCRIPTION_CHARS - 1] + "…"
    return {
        "ref": ref,
        "description": text,
        "downloads": downloads,
        "size_bytes": size,
        "license": license_id,
        "assessment": assessment(license_id, False),
        "imported": None,
    }


def _details(
    ref: str, rows: int | None, columns: list[dict[str, str]], size: int | None, license_id: str | None
) -> dict[str, Any]:
    return {
        "ref": ref,
        "configs": [{"name": "default", "splits": [{"name": "train", "rows": rows}]}],
        "columns": columns,
        "size_bytes": size,
        "license": license_id,
        "gated": False,
        "has_remote_code": False,
    }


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
            _result(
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
        return _details(ref, None, columns, size, None)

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
            out.append(_result(str(int(row["did"])), f"{row['name']}: {note}", None, None, None))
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
        return _details(self.check_ref(ref), None, columns, None, getattr(dataset, "licence", None))

    def fetch(self, ref: str, dest: Path, scratch: Path, check: Check) -> dict[str, Any]:
        dataset = self._dataset(ref)
        target = getattr(dataset, "default_target_attribute", None)
        frame, *_ = dataset.get_data(dataset_format="dataframe", target=None)
        folder = dest / "train"
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "data.parquet")
        check((folder / "data.parquet").stat().st_size)
        return {"rows": len(frame), "target": target, "dataset_name": getattr(dataset, "name", None)}


# name -> (rows train, rows test, license). Datasets with a ``train`` flag and PIL image items.
TORCHVISION_IMAGES: dict[str, tuple[int, int, str]] = {
    "MNIST": (60000, 10000, "CC BY-SA 3.0"),
    "FashionMNIST": (60000, 10000, "MIT"),
    "KMNIST": (60000, 10000, "CC BY-SA 4.0"),
    "CIFAR10": (50000, 10000, "MIT"),
    "CIFAR100": (50000, 10000, "MIT"),
}


class TorchvisionConnector:
    """The built-in torchvision image datasets, downloaded by torchvision into a scratch folder and written as an
    image folder with ``manifest.csv``. ``module`` replaces ``torchvision.datasets`` in tests."""

    def __init__(self, module: Any) -> None:
        self.module = module

    def check_ref(self, ref: str) -> str:
        if ref not in TORCHVISION_IMAGES:
            raise DataSourceError(
                f"{ref!r} is not a supported torchvision dataset; use one of {', '.join(TORCHVISION_IMAGES)}"
            )
        return ref

    def search(self, q: str, limit: int) -> list[dict[str, Any]]:
        names = [n for n in TORCHVISION_IMAGES if q.lower() in n.lower()]
        return [
            _result(
                n,
                f"{n}: image classification, {TORCHVISION_IMAGES[n][0]:,} train and {TORCHVISION_IMAGES[n][1]:,} test images",
                None,
                None,
                TORCHVISION_IMAGES[n][2],
            )
            for n in names[:limit]
        ]

    def details(self, ref: str) -> dict[str, Any]:
        train, test, license_id = TORCHVISION_IMAGES[self.check_ref(ref)]
        return {
            **_details(
                ref,
                train,
                [{"name": "image", "type": "Image"}, {"name": "label", "type": "ClassLabel"}],
                None,
                license_id,
            ),
            "configs": [
                {"name": "default", "splits": [{"name": "train", "rows": train}, {"name": "test", "rows": test}]}
            ],
        }

    def fetch(self, ref: str, dest: Path, scratch: Path, check: Check) -> dict[str, Any]:
        cls = getattr(self.module, self.check_ref(ref))
        dest.mkdir(parents=True, exist_ok=True)
        written, size = 0, 0
        with (dest / "manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
            writer = csv.DictWriter(manifest, fieldnames=["file", "split", "label"])
            writer.writeheader()
            for split, is_train in (("train", True), ("test", False)):
                data = cls(root=str(scratch), train=is_train, download=True)
                classes = [re.sub(r"[^A-Za-z0-9_.-]+", "_", str(c)) for c in getattr(data, "classes", [])]
                for index in range(len(data)):
                    image, label = data[index]
                    name = classes[label] if classes and 0 <= int(label) < len(classes) else str(int(label))
                    (dest / name).mkdir(exist_ok=True)
                    target = dest / name / f"{split}-{index + 1:06d}.png"
                    image.save(target, format="PNG")
                    size += target.stat().st_size
                    written += 1
                    writer.writerow({"file": target.relative_to(dest).as_posix(), "split": split, "label": name})
                    if written % 256 == 0:
                        check(size)
        check(size)
        return {"images": written}


# The real clients, made lazily so the SDKs stay optional. ``credentials`` is the project secret's value.
def _kaggle_api(credentials: str | None) -> Any:
    import os

    user, sep, key = (credentials or "").partition(":")
    if not sep or not user or not key:
        raise DataSourceError("Kaggle needs a project secret named in token_secret, with the value USERNAME:API_KEY")
    os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = user, key
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise ProviderUnavailableError("The kaggle package is not installed on the server (uv add kaggle)") from exc
    api = KaggleApi()
    api.authenticate()
    return api


def _openml_module() -> Any:
    try:
        import openml
    except ImportError as exc:
        raise ProviderUnavailableError("The openml package is not installed on the server (uv add openml)") from exc
    return openml


def _torchvision_module() -> Any:
    try:
        import torchvision.datasets as datasets
    except ImportError as exc:
        raise ProviderUnavailableError("The torchvision package is not installed on the server") from exc
    return datasets


def make_connector(provider_id: str, credentials: str | None = None) -> DatasetConnector:
    """The connector of a built hub; tests inject fakes by replacing this factory."""
    if provider_id == KAGGLE:
        return KaggleConnector(_kaggle_api(credentials))
    if provider_id == OPENML:
        return OpenMLConnector(_openml_module())
    if provider_id == TORCHVISION:
        return TorchvisionConnector(_torchvision_module())
    if provider_id in PLUGIN_HUBS:
        return PLUGIN_HUBS[provider_id].make(credentials)
    raise ProviderUnavailableError(f"No connector for {provider_id!r}")


ConnectorFactory = Callable[[str, str | None], DatasetConnector]


@dataclass(frozen=True)
class DatasetHub:
    """A dataset hub a plugin adds (D27 §5, kind ``connector``): ``make(credentials)`` returns its connector, the
    credentials being the project secret the user picked when ``needs_secret``."""

    id: str
    name: str
    badge: str  # two letters on the provider's tile
    color: str
    make: Callable[[str | None], DatasetConnector]
    needs_secret: bool = False
    note: str | None = None


PLUGIN_HUBS: dict[str, DatasetHub] = {}
