"""Kaggle and OpenML through the hubs plugin, against fakes of their SDKs, and what the platform says without it."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest
from api.test_data_sources import URL, _wait, env  # noqa: F401 (env is a fixture)
from first_party_plugins import without_plugin_entries
from modelwright_hubs.connectors import HUBS, KaggleConnector, OpenMLConnector

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_sources import service
from backend.core.features.data_sources.models import DataSourceError, ProviderUnavailableError
from backend.core.platform.first_party import FIRST_PARTY

HINT = "install or enable the Dataset hubs plugin on the Plugins screen"


class FakeKaggleApi:
    """The slice of ``KaggleApi`` the connector uses."""

    def __init__(self) -> None:
        self.downloads: list[str] = []

    def dataset_list(self, search: str | None = None, page: int = 1) -> list[Any]:
        item = SimpleNamespace(
            ref="zynicide/wine-reviews",
            title="Wine",
            subtitle="130k reviews",
            download_count=7,
            total_bytes=51,
            license_name="CC BY-NC-SA 4.0",
        )
        return [item] if not search or search in "wine" else []

    def dataset_list_files(self, ref: str) -> Any:
        return SimpleNamespace(files=[SimpleNamespace(name="reviews.csv", total_bytes=51)])

    def dataset_download_files(self, ref: str, path: str, unzip: bool, quiet: bool) -> None:
        self.downloads.append(ref)
        (Path(path) / "reviews.csv").write_text("id,points\n1,90\n2,88\n")


def test_kaggle_search_details_and_import_use_the_secret(env: dict[str, Any]) -> None:
    api = FakeKaggleApi()
    env["connectors"]["kaggle"] = KaggleConnector(api)
    env["secrets"]["KAGGLE_LOGIN"] = "asha:key123"
    client = env["client"]

    page = client.get(f"{URL}/kaggle/search", params={"q": "wine", "token_secret": "KAGGLE_LOGIN"}).json()
    assert page["items"][0]["ref"] == "zynicide/wine-reviews" and page["items"][0]["assessment"]["level"] == "warning"
    assert env["made"][0] == ("kaggle", "asha:key123")
    assert client.get(f"{URL}/kaggle/search", params={"q": "wine", "token_secret": "MISSING"}).status_code == 422
    assert client.get(f"{URL}/kaggle/filters").json() == []
    details = client.get(
        f"{URL}/kaggle/details", params={"ref": "zynicide/wine-reviews", "token_secret": "KAGGLE_LOGIN"}
    )
    assert details.json()["columns"] == [{"name": "reviews.csv", "type": "file"}]
    assert (
        client.get(f"{URL}/kaggle/details", params={"ref": "no spaces", "token_secret": "KAGGLE_LOGIN"}).status_code
        == 422
    )

    accepted = client.post(
        f"{URL}/kaggle/imports",
        json={"ref": "zynicide/wine-reviews", "splits": [], "name": "wine", "token_secret": "KAGGLE_LOGIN"},
    )
    assert accepted.status_code == 202, accepted.text
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["imported_from"]["provider"] == "kaggle" and api.downloads == ["zynicide/wine-reviews"]
    assert (Path(meta["path"]) / "reviews.csv").is_file()
    hit = client.get(f"{URL}/kaggle/search", params={"q": "wine", "token_secret": "KAGGLE_LOGIN"}).json()["items"][0]
    assert hit["imported"]["dataset_id"] == meta["id"]


def test_a_connector_import_over_the_size_cap_fails_and_cleans_up(env: dict[str, Any]) -> None:
    api = FakeKaggleApi()
    api.dataset_list_files = lambda ref: SimpleNamespace(files=[SimpleNamespace(name="big", total_bytes=2**30)])  # type: ignore[method-assign]
    env["connectors"]["kaggle"] = KaggleConnector(api)
    accepted = env["client"].post(f"{URL}/kaggle/imports", json={"ref": "a/b", "splits": [], "name": "big"})
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "failed" and "limit" in record["error"] and api.downloads == []
    assert not any((env["datasets"].root / ".imports").glob("*/*"))


def test_openml_search_and_import_write_one_parquet_table(env: dict[str, Any]) -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "class": ["a", "b", "a"]})

    class Dataset:
        name, default_target_attribute, licence, features = "iris", "class", "Public", {}

        def get_data(self, dataset_format: str, target: str | None) -> tuple[Any, ...]:
            return frame, None, None, None

    listing = pd.DataFrame(
        {"did": [61, 62], "name": ["iris", "wine"], "NumberOfInstances": [150, 178], "NumberOfFeatures": [5, 14]}
    )
    api = SimpleNamespace(
        datasets=SimpleNamespace(
            list_datasets=lambda **kw: listing, get_dataset=lambda did, download_data=True: Dataset()
        )
    )
    env["connectors"]["openml"] = OpenMLConnector(api)
    client = env["client"]
    items = client.get(f"{URL}/openml/search", params={"q": "IRI"}).json()["items"]
    assert [i["ref"] for i in items] == ["61"] and "150 rows" in items[0]["description"]
    assert client.post(f"{URL}/openml/imports", json={"ref": "iris", "splits": []}).status_code == 422
    accepted = client.post(f"{URL}/openml/imports", json={"ref": "61", "splits": [], "name": "iris"})
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["kind"] == "table" and meta["imported_from"]["target"] == "class"
    assert len(pq.read_table(next(Path(meta["path"]).rglob("*.parquet")))) == 3


def test_the_hubs_are_listed_as_before_the_move(env: dict[str, Any]) -> None:
    assert next(p for p in FIRST_PARTY if p.name == "hubs").provides == {"connector": {h.id: h.name for h in HUBS}}
    listed = env["client"].get(f"{URL}/providers").json()
    found = {p["id"]: p for p in listed}
    assert [p["id"] for p in listed].count("kaggle") == 1
    assert all(found[h.id]["status"] == "available" and found[h.id]["sort_options"] for h in HUBS)
    assert found["kaggle"]["needs_secret"] and not found["openml"]["needs_secret"]
    kinds = [p["kind"] for p in listed]
    assert kinds == sorted(kinds)  # hubs before storage


def test_kaggle_without_a_usable_secret_says_what_it_needs() -> None:
    for credentials in (None, "no-colon", ":key"):
        with pytest.raises(DataSourceError, match="USERNAME:API_KEY"):
            HUBS[0].make(credentials)


def test_without_the_plugin_the_platform_names_it(env: dict[str, Any], tmp_path: Path) -> None:
    client = env["client"]
    with without_plugin_entries("connector"):
        found = {p["id"]: p for p in client.get(f"{URL}/providers").json()}
        assert all(found[h.id]["status"] == "plugin" and found[h.id]["note"] == HINT for h in HUBS)
        assert found["torchvision"]["status"] == "available"
        for refused in (
            client.get(f"{URL}/openml/search"),
            client.post(f"{URL}/openml/imports", json={"ref": "61", "splits": []}),
        ):
            assert refused.status_code >= 400 and HINT in refused.text
        # A job saved while the plugin was there does not fall through to Hugging Face.
        config = service.HubImportConfig(project_id="default", provider_id="kaggle", ref="a/b", name="x")
        with pytest.raises(ProviderUnavailableError, match=HINT):
            asyncio.run(service.run_import(config, None, DatasetStore(tmp_path / "d", 2**20)))  # type: ignore[arg-type]
