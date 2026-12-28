"""The builder's stage palette and the inspector's compact forms fit the stage catalog."""

from fastapi.testclient import TestClient

from backend.core.pipeline.engine.stage_catalog import stage_catalog, stage_palette
from backend.main import app


def test_every_palette_row_is_a_catalog_stage_or_marked_planned() -> None:
    ids = {stage["id"] for stage in stage_catalog()}
    listed = [item for group in stage_palette() for item in group["items"]]
    for item in listed:
        assert item["stage"] in ids or (item["stage"] is None and item["note"]), item
    # every stage can be added from the palette
    assert ids == {item["stage"] for item in listed if item["stage"]}


def test_inspector_fields_name_settings_of_their_stage() -> None:
    for stage in stage_catalog():
        spec = stage.get("inspector")
        if not spec:
            continue
        keys = {f["key"] for f in stage["fields"] + stage.get("advancedFields", [])}
        for field in spec["fields"]:
            assert field["key"] in keys, (stage["id"], field["key"])
            assert field.get("as", "control") in {"control", "toggle", "input"}


def test_the_stages_route_serves_the_palette() -> None:
    body = TestClient(app).get("/api/v1/pipelines/stages").json()
    assert body["palette"] == stage_palette()
    labels = [g["label"] for g in body["palette"]]
    assert labels[:3] == ["Data", "Model", "Evaluate & ship"]
    assert labels[3:] in ([], ["From plugins"]), "only an installed plugin with stages adds a group"
