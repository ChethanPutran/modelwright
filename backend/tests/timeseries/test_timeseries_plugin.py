"""The ``modelwright-timeseries`` plugin: a project started from it, and what the platform says without it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from api.test_project_from_template import API, Stores, client, stores  # noqa: F401 (fixtures)
from api.test_project_from_template import test_featurized_starting_data_trains_the_starting_graph as check_starter
from fastapi.testclient import TestClient
from first_party_plugins import registered, without_plugin_entries

from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.model_studio.wizard import modality_tasks
from backend.core.pipeline.engine import templates
from backend.core.pipeline.engine.stage_catalog import stage_catalog

HINT = "install or enable the Time series plugin on the Plugins screen"


@pytest.fixture
def plugin() -> Iterator[None]:
    with registered("modelwright-timeseries"):
        yield


def _start(client: TestClient) -> dict[str, object]:
    return next(t for t in client.get(f"{API}/projects/templates").json() if t["id"] == "time_series")


def test_a_project_starts_with_the_forecaster_its_series_and_a_graph(
    plugin: None, client: TestClient, stores: Stores, tmp_path: Path
) -> None:
    assert not _start(client)["disabled"]
    project = client.post(f"{API}/projects", json={"name": "Series", "template_id": "time_series"}).json()
    [saved] = stores.definitions(project["id"])
    assert saved["name"] == "Time-series forecaster"
    assert [d["kind"] for d in stores.datasets.list(project["id"])] == ["time_series"]
    check_starter(client, stores, "time_series_forecaster", tmp_path)


def test_the_wizard_offers_forecasting(plugin: None) -> None:
    [series] = [m for m in modality_tasks() if m["modality"] == "time_series"]
    assert [t["id"] for t in series["tasks"]] == ["classification", "forecasting"]


def test_without_the_plugin_the_platform_names_it(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(templates, "TEMPLATES", [t for t in templates.TEMPLATES if t.id != "time_series_forecaster"])
    with without_plugin_entries("modality"):
        start = _start(client)
        assert start["disabled"] and HINT in str(start["disabled_reason"])
        refused = client.post(f"{API}/projects", json={"name": "X", "template_id": "time_series"})
        assert refused.status_code == 400 and HINT in refused.json()["detail"]
        missing = client.post(f"{API}/projects", json={"name": "X", "pipeline_template_id": "time_series_forecaster"})
        assert missing.status_code == 404 and HINT in missing.json()["detail"]
        fields = next(s for s in stage_catalog() if s["id"] == "featurize")["fields"]
        field = next(f for f in fields if f["key"] == "modality")
        [option] = [o for o in field["options"] if o["value"] == "timeseries"]
        assert option["disabled"] and option["note"] == HINT and field["default"] == "tabular"
        with pytest.raises(ValueError, match=HINT):
            get_modality("timeseries")
