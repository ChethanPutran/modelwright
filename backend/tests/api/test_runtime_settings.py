"""Editable runtime settings (TODO.md): PATCH /settings/runtime validates, needs the admin role, is audited, persists
across a reload of the settings and applies at once (worker pool, upload limit, scraper rate ceiling)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import settings as settings_routes
from backend.core.engines.data_collection.sources import PoliteHttpClient
from backend.core.pipeline.execution.async_executor import AsyncExecutor
from backend.core.pipeline.execution.resource_manager import ResourceManager
from backend.core.platform import runtime_settings
from backend.core.platform.backends import EXECUTION_BACKENDS, ExecutionBackend
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.core.tenancy.identity.store import Principal
from backend.dependencies.data import get_dataset_store
from backend.main import app

URL = "/api/v1/settings/runtime"


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Saved values go to a temporary folder; the editable settings get their values back after the test."""
    monkeypatch.setattr(settings, "USER_CONFIG_PATH", tmp_path)
    for key in runtime_settings.EDITABLE_KEYS:
        monkeypatch.setattr(settings, key, getattr(settings, key))
    return tmp_path


@pytest.fixture
def client(isolated_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def _fields(sections: list[dict]) -> dict[str, dict]:
    return {f["key"]: f for s in sections for g in s["groups"] for f in g["fields"]}


def test_catalog_marks_the_editable_settings_with_their_limits(client: TestClient) -> None:
    fields = _fields(client.get("/api/v1/settings/catalog").json())
    editable = {key for key, f in fields.items() if f["editable"]}
    assert editable == set(runtime_settings.EDITABLE_KEYS)
    assert fields["PIPELINE_WORKERS"]["min"] == 1 and fields["PIPELINE_WORKERS"]["max"] == 64
    assert fields["PIPELINE_WORKERS"]["step"] == 1
    assert fields["SCRAPER_MAX_REQUESTS_PER_SECOND"]["max"] == 20
    assert not fields["MAX_UPLOAD_MB"]["requires_restart"] and not fields["MAX_UPLOAD_MB"]["overridden"]
    assert not fields["REDIS_URL"]["editable"] and fields["REDIS_URL"]["min"] is None


def test_patch_saves_applies_audits_and_returns_the_catalog(client: TestClient, isolated_settings: Path) -> None:
    response = client.patch(URL, json={"MAX_UPLOAD_MB": 3, "SCRAPER_MAX_REQUESTS_PER_SECOND": 0.5})
    assert response.status_code == 200, response.text
    fields = _fields(response.json())
    assert fields["MAX_UPLOAD_MB"]["value"] == 3 and fields["MAX_UPLOAD_MB"]["overridden"]
    assert settings.MAX_UPLOAD_MB == 3
    saved = json.loads((isolated_settings / runtime_settings.OVERRIDES_FILE_NAME).read_text())
    assert saved == {"MAX_UPLOAD_MB": 3, "SCRAPER_MAX_REQUESTS_PER_SECOND": 0.5}

    # Live: the next upload is checked against the new limit, the next scraper client is held to the ceiling.
    assert get_dataset_store().max_bytes == 3 * 2**20
    assert PoliteHttpClient(timeout=5, requests_per_second=4.0, max_concurrency=1).requests_per_second == 0.5

    events = client.get("/api/v1/audit/events", params={"action": "settings_changed"}).json()["items"]
    assert len(events) == 1 and events[0]["resource_type"] == "setting" and events[0]["outcome"] == "success"
    detail = client.get(f"/api/v1/audit/events/{events[0]['id']}").json()
    assert detail["changes"]["MAX_UPLOAD_MB"]["after"] == "3"


@pytest.mark.parametrize(
    "body",
    [
        {"MAX_UPLOAD_MB": 0},
        {"PIPELINE_WORKERS": 65},
        {"SCRAPER_MAX_REQUESTS_PER_SECOND": 50},
        {"REDIS_URL": "redis://elsewhere"},  # not on the allow-list
        {"API_TOKENS": "sha256:00"},
        {},
    ],
)
def test_invalid_or_unlisted_values_are_refused_and_nothing_is_saved(
    client: TestClient, isolated_settings: Path, body: dict
) -> None:
    before = settings.MAX_UPLOAD_MB
    response = client.patch(URL, json=body)
    assert response.status_code == 422
    if body:
        assert response.json()["detail"][0]["loc"][-1] == next(iter(body))
    assert settings.MAX_UPLOAD_MB == before
    assert not (isolated_settings / runtime_settings.OVERRIDES_FILE_NAME).exists()


def test_patch_needs_the_admin_role(isolated_settings: Path) -> None:
    assert auth.action_for("PATCH", "/settings/runtime") == "admin"
    api = FastAPI()
    api.include_router(settings_routes.router, prefix="/api/v1")
    for role in ("viewer", "developer", "maintainer"):
        principal = Principal(subject=role, name=role, role=role, via="token")
        api.dependency_overrides[settings_routes.auth.current_principal] = lambda p=principal: p
        assert TestClient(api).patch(URL, json={"MAX_UPLOAD_MB": 5}).status_code == 403
    assert not (isolated_settings / runtime_settings.OVERRIDES_FILE_NAME).exists()


def test_saved_values_survive_a_reload_of_the_settings(isolated_settings: Path) -> None:
    runtime_settings.save(settings, runtime_settings.RuntimeSettingsUpdate(PIPELINE_WORKERS=9))
    runtime_settings.save(settings, runtime_settings.RuntimeSettingsUpdate(MAX_UPLOAD_MB=7))
    fresh = settings.model_copy(update={"PIPELINE_WORKERS": 4, "MAX_UPLOAD_MB": 1024})
    assert runtime_settings.apply_saved(fresh) == {"PIPELINE_WORKERS": 9, "MAX_UPLOAD_MB": 7}
    assert fresh.PIPELINE_WORKERS == 9 and fresh.MAX_UPLOAD_MB == 7


def test_a_damaged_saved_file_is_ignored(isolated_settings: Path) -> None:
    path = isolated_settings / runtime_settings.OVERRIDES_FILE_NAME
    fresh = settings.model_copy(update={"MAX_UPLOAD_MB": 1024})
    for text in ("{not json", json.dumps({"MAX_UPLOAD_MB": -1}), json.dumps({"DEBUG": False})):
        path.write_text(text)
        assert runtime_settings.apply_saved(fresh) == {}
        assert fresh.MAX_UPLOAD_MB == 1024


def test_worker_pool_is_resized_live_with_its_handlers() -> None:
    async def scenario() -> None:
        pool = AsyncExecutor(pipeline_executor=Mock(), resource_manager=ResourceManager(), num_workers=2)

        async def handler(job: object) -> None:
            return None

        pool.register_handler("training", handler)
        await pool.start()
        try:
            await pool.resize(4)
            assert len(pool.workers) == 4
            assert all(w._running and w._handlers == {"training": handler} for w in pool.workers)
            await pool.resize(1)
            assert [w.worker_id for w in pool.workers] == ["worker-0"]
            with pytest.raises(ValueError, match="at least one"):
                await pool.resize(0)
        finally:
            await pool.stop()

    asyncio.run(scenario())


def test_patching_workers_resizes_the_orchestrator_pool(client: TestClient) -> None:
    from backend.dependencies.controller import get_orchestrator

    pool = get_orchestrator().async_executor
    original = len(pool.workers)
    try:
        assert client.patch(URL, json={"PIPELINE_WORKERS": original + 2}).status_code == 200
        assert settings.PIPELINE_WORKERS == original + 2 and len(pool.workers) == original + 2
    finally:
        asyncio.run(pool.resize(original))


def test_backup_restore_and_reset_carry_the_runtime_overrides(isolated_settings: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ISS-0273: a backup holds the saved runtime values; restore sets them again and reset clears them."""
    from backend.controllers.settings_controller import InvalidBackupError, SettingsController

    monkeypatch.setattr(settings, "BACKUP_DIR", isolated_settings / "backups")
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 2048)
    orchestrator = Mock()

    async def noop(_: int) -> None:
        return None

    orchestrator.resize_worker_pool = noop
    controller = SettingsController(orchestrator)

    async def scenario() -> None:
        await controller.update_runtime_settings(runtime_settings.RuntimeSettingsUpdate(MAX_UPLOAD_MB=3000))
        backup = (await controller.create_backup())["backup_id"]
        await controller.update_runtime_settings(runtime_settings.RuntimeSettingsUpdate(MAX_UPLOAD_MB=4096))
        assert settings.MAX_UPLOAD_MB == 4096

        await controller.restore_backup(backup)
        assert settings.MAX_UPLOAD_MB == 3000
        assert runtime_settings.current_overrides(settings) == {"MAX_UPLOAD_MB": 3000}

        await controller.reset_settings()
        assert runtime_settings.current_overrides(settings) == {}
        assert not runtime_settings.overrides_path(isolated_settings).exists()
        assert settings.MAX_UPLOAD_MB != 3000 and settings.MAX_UPLOAD_MB != 4096  # back to backend/.env or the default
        assert not runtime_settings.is_overridden(settings, "MAX_UPLOAD_MB")

        # A backup written with an out-of-range value is refused and changes nothing.
        broken = controller.backup_dir / "backup_bad.json"
        broken.write_text(json.dumps({"settings": {}, "runtime_overrides": {"MAX_UPLOAD_MB": 0}}))
        with pytest.raises(InvalidBackupError):
            await controller.restore_backup("backup_bad")
        # A backup from before ISS-0273 has no overrides key: the saved values stay as they are.
        await controller.update_runtime_settings(runtime_settings.RuntimeSettingsUpdate(MAX_UPLOAD_MB=5000))
        old = controller.backup_dir / "backup_old.json"
        old.write_text(json.dumps({"settings": {}}))
        await controller.restore_backup("backup_old")
        assert settings.MAX_UPLOAD_MB == 5000

    asyncio.run(scenario())


def test_the_execution_backend_is_saved_now_and_applied_at_the_next_start(
    client: TestClient, isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    response = client.patch(URL, json={"ORCHESTRATION_BACKEND": "shared_memory", "COMPUTE_IDLE_GPU_TAKES_CPU": False})
    assert response.status_code == 200, response.text
    fields = _fields(response.json())
    backend = fields["ORCHESTRATION_BACKEND"]
    assert backend["editable"] and backend["requires_restart"]
    assert backend["value"] == "local" and backend["pending"] == "shared_memory"  # the running process keeps local
    assert settings.ORCHESTRATION_BACKEND == "local"
    assert settings.COMPUTE_IDLE_GPU_TAKES_CPU is False and fields["COMPUTE_IDLE_GPU_TAKES_CPU"]["pending"] is None

    runtime_settings.apply_saved(settings)  # what the next start does
    assert settings.ORCHESTRATION_BACKEND == "shared_memory"
    assert _fields(client.get("/api/v1/settings/catalog").json())["ORCHESTRATION_BACKEND"]["pending"] is None
    refused = client.patch(URL, json={"ORCHESTRATION_BACKEND": "kubernetes"})  # the server would not start with it
    assert refused.status_code == 422 and "no execution backend 'kubernetes'" in refused.json()["detail"]


def test_a_plugins_execution_backend_can_be_chosen(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    monkeypatch.setitem(EXECUTION_BACKENDS, "courier", ExecutionBackend("courier", "Courier", "By courier.", object))
    response = client.patch(URL, json={"ORCHESTRATION_BACKEND": "courier"})
    assert response.status_code == 200, response.text
    assert _fields(response.json())["ORCHESTRATION_BACKEND"]["pending"] == "courier"
    monkeypatch.delitem(EXECUTION_BACKENDS, "courier")
    # The saved file is read before the plugins load, so the value is kept and the other settings are not lost.
    assert runtime_settings.current_overrides(settings)["ORCHESTRATION_BACKEND"] == "courier"


@pytest.mark.parametrize(
    "body",
    [
        {"DATA_GENERATION_LLM_URLS": ["not a url"]},
        {"CORS_ORIGINS": ["ftp://x"]},
        {"INPUT_PATH_ROOTS": ["relative/dir"]},
        {"COMPUTE_MACHINE_RATES": ["lab"]},
        {"SPARK_CONF": ["key=value"]},
        {"COMPUTE_CURRENCY": "usd"},
    ],
)
def test_list_and_text_settings_are_validated(client: TestClient, isolated_settings: Path, body: dict) -> None:
    response = client.patch(URL, json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == next(iter(body))


def test_list_and_text_settings_are_saved_and_applied(client: TestClient, isolated_settings: Path) -> None:
    body = {"DATA_GENERATION_LLM_URLS": [" http://10.0.0.5:8000/v1 ", ""], "ASSISTANT_MODEL": "my-model"}
    response = client.patch(URL, json=body)
    assert response.status_code == 200, response.text
    assert settings.DATA_GENERATION_LLM_URLS == ["http://10.0.0.5:8000/v1"]
    assert settings.ASSISTANT_MODEL == "my-model"
