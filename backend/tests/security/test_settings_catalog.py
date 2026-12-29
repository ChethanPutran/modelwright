"""GET /settings/catalog: the effective configuration, read-only, with no secret values (ISS-0060)."""

from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import settings as settings_routes
from backend.core.platform.config import settings
from backend.core.platform.settings_catalog import display_path, settings_catalog
from backend.core.tenancy.identity.store import Principal


def _fields(sections: list) -> dict:
    return {f.key: f for s in sections for g in s.groups for f in g.fields}


def test_catalog_reports_effective_values_and_hides_secrets() -> None:
    cfg = settings.model_copy(
        update={
            "PIPELINE_WORKERS": 7,
            "REDIS_URL": "redis://:hunter2@redis:6379/0",
            "S3_SECRET_ACCESS_KEY": "very-secret-key",
            "DEPLOY_RUNNER_TOKEN": "",
        }
    )
    sections = settings_catalog(cfg)
    fields = _fields(sections)
    assert len({s.id for s in sections}) == len(sections)
    assert all(hasattr(cfg, key) for key in fields)  # every entry is a real setting
    assert fields["PIPELINE_WORKERS"].value == 7
    assert fields["REDIS_URL"].value == "redis://***@redis:6379/0"
    assert fields["S3_SECRET_ACCESS_KEY"].value is True and fields["DEPLOY_RUNNER_TOKEN"].value is False
    assert fields["RUNTIME_PATH"].value == display_path(cfg.RUNTIME_PATH, cfg)
    dumped = json.dumps([s.model_dump() for s in sections])
    assert "hunter2" not in dumped and "very-secret-key" not in dumped


def test_folders_are_shown_relative_to_the_application_root(tmp_path) -> None:
    root = settings.REPO_ROOT
    cfg = settings.model_copy(
        update={"DATA_STORAGE_PATH": root / "var" / "data", "MODEL_STORAGE_PATH": tmp_path / "models"}
    )
    fields = _fields(settings_catalog(cfg))
    assert fields["DATA_STORAGE_PATH"].value == "var/data"
    assert fields["MODEL_STORAGE_PATH"].value == str(tmp_path / "models")  # outside the root: absolute
    assert display_path(root) == "."


def test_catalog_needs_the_admin_role() -> None:
    app = FastAPI()
    app.include_router(settings_routes.router, prefix="/api/v1")
    viewer = Principal(subject="v", name="viewer", role="viewer", via="token")
    app.dependency_overrides[settings_routes.auth.current_principal] = lambda: viewer
    with TestClient(app) as client:
        assert client.get("/api/v1/settings/catalog").status_code == 403
    app.dependency_overrides[settings_routes.auth.current_principal] = lambda: Principal(
        subject="a", name="admin", role="admin", via="token"
    )
    with TestClient(app) as client:
        body = client.get("/api/v1/settings/catalog").json()
    assert body[0]["id"] == "general" and body[0]["groups"][0]["fields"][0]["key"] == "APP_NAME"


def test_every_tab_is_grouped_and_visibility_rules_name_real_settings_and_values() -> None:
    sections = settings_catalog()
    fields = _fields(sections)
    assert [s.id for s in sections] == [
        "general", "execution", "machines", "costs", "storage", "data", "security", "deployment"
    ]
    assert all(s.description and s.groups and all(g.title and g.fields for g in s.groups) for s in sections)
    for field in fields.values():
        for key, values in field.visible_when.items():
            control = fields[key]  # a rule names a setting on the screen
            assert key != field.key and values
            if control.type == "choice":
                assert set(values) <= {o.value for o in control.options}
            if control.type == "boolean":
                assert all(isinstance(v, bool) for v in values)
    # Settings of a mode not in use are hidden: Redis only for shared workers, S3 only for the s3 store.
    assert fields["REDIS_URL"].visible_when == {"ORCHESTRATION_BACKEND": ["shared_memory"]}
    assert fields["S3_BUCKET"].visible_when == {"ARTIFACT_STORE": ["s3"]} and not fields["ARTIFACT_STORE"].visible_when


def test_advanced_settings_are_real_and_leave_every_group_something_to_show() -> None:
    from backend.core.platform.settings_catalog import ADVANCED_KEYS

    groups = [g for s in settings_catalog() for g in s.groups]
    keys = {f.key for g in groups for f in g.fields}
    assert ADVANCED_KEYS <= keys
    for group in groups:
        assert any(not f.advanced for f in group.fields), group.title
        assert all(f.advanced == (f.key in ADVANCED_KEYS) for f in group.fields)
