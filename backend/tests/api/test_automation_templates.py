"""GET /automations/templates: ready-made drafts built only from types the catalog offers."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.core.features.automations.catalog import spec
from backend.core.features.automations.templates import templates
from backend.main import app


def test_every_template_uses_only_available_catalog_types() -> None:
    assert len({t["id"] for t in templates()}) == len(templates())
    for t in templates():
        trigger = spec("trigger", t["trigger"]["type"])
        assert trigger is not None and not trigger["disabled"], t["id"]
        for kind, steps in (("condition", t["conditions"]), ("action", t["actions"])):
            for step in steps:
                found = spec(kind, step["type"])
                assert found is not None and not found["disabled"], (t["id"], step["type"])
        assert t["actions"] and t["needs"], t["id"]


def test_templates_are_served() -> None:
    resp = TestClient(app).get("/api/v1/automations/templates")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert {t["id"] for t in body} >= {"nightly_run", "retrain_on_new_data", "notify_on_failure"}
    assert body[0]["trigger"]["type"] and body[0]["description"]
