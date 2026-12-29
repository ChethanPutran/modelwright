"""Project secrets (d21 "Secrets", d17 §8): write-only, encrypted at rest, per project, resolved and logged per step."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import sqlite3
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.core.platform.config import Environment, settings
from backend.core.platform.logging_config import RedactingFormatter
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.core.tenancy.secrets import crypto, runtime
from backend.core.tenancy.secrets.store import SecretAccessError, get_secret_store, reset_secret_store
from backend.main import app

VALUE = "hf_super-secret-value-123"


def _reset() -> None:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_secret_store())


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    _reset()
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode())
    yield TestClient(app)
    _reset()


def _add(client: TestClient, name: str = "HF_TOKEN", headers: dict[str, str] | None = None, **extra: Any) -> Any:
    body = {"name": name, "value": VALUE, "scope": "project", "stages": ["data_collection"], **extra}
    return client.post("/api/v1/secrets", json=body, headers=headers or {})


def test_values_are_write_only_and_encrypted_at_rest(client: TestClient, tmp_path: Path, caplog: Any) -> None:
    caplog.set_level(logging.DEBUG)
    created = _add(client)
    assert created.status_code == 201, created.text
    secret = created.json()
    assert secret["name"] == "HF_TOKEN" and secret["scope_label"] == "Project"
    assert secret["rotation_state"] == "no_policy" and secret["created_by"]["name"] == "Local user"
    listed = client.get("/api/v1/secrets").json()
    assert [s["name"] for s in listed] == ["HF_TOKEN"]
    assert VALUE not in created.text and VALUE not in str(listed)

    with sqlite3.connect(tmp_path / "runs.db") as db:
        stored = db.execute("select value, data_key from secrets").fetchone()
        audit = db.execute("select details, summary from audit_events").fetchall()
    assert VALUE not in "".join(stored) and VALUE.encode() not in base64.urlsafe_b64decode(stored[0])
    assert VALUE not in str(audit)
    assert VALUE not in caplog.text


def test_names_stages_and_duplicates_are_checked(client: TestClient) -> None:
    assert _add(client).status_code == 201
    assert _add(client).status_code == 409
    assert _add(client, name="hf_token").status_code == 422
    assert _add(client, name="KAGGLE_KEY", stages=[]).status_code == 422
    assert _add(client, name="KAGGLE_KEY", stages=["storage"]).status_code == 422
    assert _add(client, name="KAGGLE_KEY", value="").status_code == 422
    run_scoped = _add(client, name="WANDB_KEY", scope="run", execution_id="c1d2e3f4-0000-4000-8000-000000000012")
    assert run_scoped.status_code == 404


def test_edit_rotate_delete_and_their_audit_events(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _add(client)
    edited = client.patch("/api/v1/secrets/HF_TOKEN", json={"stages": ["data_collection", "finetuning"]})
    assert edited.json()["stages"] == ["data_collection", "finetuning"]
    first_rotation = edited.json()["rotated_at"]
    monkeypatch.setattr(settings, "SECRET_ROTATION_DAYS", 10)
    rotated = client.post("/api/v1/secrets/HF_TOKEN/rotate", json={"value": "new-value"}).json()
    assert rotated["rotated_at"] > first_rotation
    assert rotated["rotation_policy_days"] == 10 and rotated["rotation_state"] == "due_soon"
    assert client.patch("/api/v1/secrets/NOPE", json={"stages": ["training"]}).status_code == 404
    assert client.delete("/api/v1/secrets/HF_TOKEN").status_code == 204
    assert client.delete("/api/v1/secrets/HF_TOKEN").status_code == 404
    assert client.get("/api/v1/secrets").json() == []

    events = client.get("/api/v1/audit/events", params={"resource_type": "secret"}).json()["items"]
    assert [(e["action"], e["outcome"]) for e in events] == [
        ("secret_deleted", "failed"),
        ("secret_deleted", "success"),
        ("secret_updated", "failed"),
        ("secret_rotated", "success"),
        ("secret_updated", "success"),
        ("secret_created", "success"),
    ]
    detail = client.get(f"/api/v1/audit/events/{events[4]['id']}").json()
    assert detail["changes"] == {"stages": {"before": "data_collection", "after": "data_collection, finetuning"}}
    assert events[4]["project_id"] == "default"


def test_secrets_are_per_project(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "Vision"}).json()
    other = {"X-Project-Id": project["id"]}
    _add(client)
    assert client.get("/api/v1/secrets", headers=other).json() == []
    assert client.delete("/api/v1/secrets/HF_TOKEN", headers=other).status_code == 404
    assert _add(client, headers=other).status_code == 201  # the same name in another project
    assert len(client.get("/api/v1/secrets").json()) == 1


def test_only_maintainers_and_above_see_or_change_secrets(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    admin_token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(admin_token))
    admin = {"Authorization": f"Bearer {admin_token}"}
    dev = client.post("/api/v1/auth/users", json={"name": "Dev", "role": "developer"}, headers=admin).json()
    token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": dev["id"]}, headers=admin).json()
    as_dev = {"Authorization": f"Bearer {token['token']}"}
    assert client.get("/api/v1/secrets", headers=as_dev).status_code == 403
    assert client.get("/api/v1/secrets/usage", headers=as_dev).status_code == 403
    assert _add(client, headers=as_dev).status_code == 403
    assert _add(client, headers=admin).status_code == 201


def _job(stage_node_type: str, config: dict[str, Any], project_id: str | None = "default") -> Any:
    return SimpleNamespace(
        config=None,
        execution_id="c1d2e3f4-0000-4000-8000-000000000012",
        metadata={
            "node_config": config,
            "node_type": stage_node_type,
            "node_id": "collect",
            "project_id": project_id,
            "execution_id": "c1d2e3f4-0000-4000-8000-000000000012",
            "run_number": 12,
        },
    )


def test_steps_read_referenced_secrets_and_denials_are_logged(client: TestClient) -> None:
    _add(client)
    seen: dict[str, str] = {}

    async def handler(job: Any) -> dict[str, Any]:
        seen["value"] = runtime.step_secret("HF_TOKEN")
        with pytest.raises(KeyError):
            runtime.step_secret("OTHER")
        return {}

    job = _job("data_ingestion", {"sources": ["hf"], "auth": {"token": "secret://HF_TOKEN"}})
    asyncio.run(runtime.with_secrets(handler)(job))
    assert seen["value"] == VALUE
    assert job.metadata["node_config"]["auth"]["token"] == "secret://HF_TOKEN"  # settings keep the reference

    with pytest.raises(SecretAccessError, match="not allowed for the training stage"):
        asyncio.run(runtime.with_secrets(handler)(_job("model_training", {"token": "secret://HF_TOKEN"})))
    with pytest.raises(SecretAccessError, match="no such secret"):
        asyncio.run(runtime.with_secrets(handler)(_job("data_ingestion", {"token": "secret://MISSING"})))
    with pytest.raises(SecretAccessError, match="has no project"):
        asyncio.run(runtime.with_secrets(handler)(_job("data_ingestion", {"t": "secret://HF_TOKEN"}, None)))

    usage = client.get("/api/v1/secrets/usage").json()
    assert [(u["name"], u["outcome"], u["stage"]) for u in usage["items"]] == [
        ("MISSING", "denied", "data_collection"),
        ("HF_TOKEN", "denied", "training"),
        ("HF_TOKEN", "read", "data_collection"),
    ]
    assert usage["items"][2]["description"] == "Read by run #12 · data_collection"
    page = client.get("/api/v1/secrets/usage", params={"limit": 2, "name": "HF_TOKEN"}).json()
    assert len(page["items"]) == 2 and page["next_cursor"] is None
    first = client.get("/api/v1/secrets/usage", params={"limit": 1}).json()
    second = client.get("/api/v1/secrets/usage", params={"limit": 1, "cursor": first["next_cursor"]}).json()
    assert second["items"][0]["name"] == "HF_TOKEN" and second["items"][0]["outcome"] == "denied"
    assert asyncio.run(runtime.resolve_step_secrets(_job("data_ingestion", {"x": "plain"}))) == {}


def test_a_key_file_is_made_when_no_key_is_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    monkeypatch.setattr(settings, "SECRETS_KEY", "")
    sealed = crypto.seal("default", "A", "value")
    assert stat.S_IMODE(crypto.key_file().stat().st_mode) == 0o600
    assert crypto.unseal("default", "A", sealed) == "value"
    with pytest.raises(crypto.SecretKeyError):
        crypto.unseal("default", "B", sealed)  # bound to the secret's name
    monkeypatch.setattr(settings, "SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode())
    with pytest.raises(crypto.SecretKeyError, match="another platform key"):
        crypto.unseal("default", "A", sealed)
    monkeypatch.setattr(settings, "SECRETS_KEY", "short")
    with pytest.raises(crypto.SecretKeyError):
        crypto.seal("default", "A", "value")


def test_store_usage_rejects_a_bad_cursor(client: TestClient) -> None:
    assert client.get("/api/v1/secrets/usage", params={"cursor": "%%"}).status_code == 422
    assert asyncio.run(get_secret_store().list_secrets("default")) == []


GCP_KEY = '{"type": "service_account", "client_email": "a@b.iam.gserviceaccount.com", "private_key": "-----BEGIN"}'
AZURE_CONN = "DefaultEndpointsProtocol=https;AccountName=acct;AccountKey=abc==;EndpointSuffix=core.windows.net"


def test_secret_types_list_each_cloud(client: TestClient) -> None:
    types = client.get("/api/v1/secrets/types").json()
    assert {t["provider"] for t in types} >= {"aws", "gcp", "azure", "huggingface"}
    assert all(t["format_hint"] and t["suggested_name"] for t in types)


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("aws_access_keys", "AKIAEXAMPLE:wJalrSecret"),
        ("gcp_service_account", GCP_KEY),
        ("azure_connection_string", AZURE_CONN),
        ("azure_service_principal", '{"tenant_id": "t", "client_id": "c", "client_secret": "s"}'),
        ("huggingface_token", "hf_abc123"),
    ],
)
def test_add_secret_accepts_a_well_formed_value(client: TestClient, kind: str, value: str) -> None:
    resp = client.post(
        "/api/v1/secrets",
        json={"name": "CLOUD_KEY", "value": value, "scope": "project", "stages": ["data_collection"], "kind": kind},
    )
    assert resp.status_code == 201, resp.text


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("aws_access_keys", "justonetoken"),
        ("gcp_service_account", "not json"),
        ("gcp_service_account", '{"type": "authorized_user"}'),
        ("azure_connection_string", "AccountName=only"),
        ("huggingface_token", "abc"),
    ],
)
def test_add_secret_rejects_a_malformed_value_without_echoing_it(client: TestClient, kind: str, value: str) -> None:
    resp = client.post(
        "/api/v1/secrets",
        json={"name": "CLOUD_KEY", "value": value, "scope": "project", "stages": ["data_collection"], "kind": kind},
    )
    assert resp.status_code == 422
    assert value not in resp.text
    assert client.get("/api/v1/secrets").json() == []


def test_add_secret_without_a_kind_is_unchecked(client: TestClient) -> None:
    assert _add(client, value="anything").status_code == 201


def test_add_secret_with_unknown_kind_is_refused(client: TestClient) -> None:
    assert _add(client, kind="nope").status_code == 422


def test_a_secret_without_stages_says_what_to_do(client: TestClient) -> None:
    """ISS-0276: the message ended in "unknown: none"."""
    empty = _add(client, stages=[])
    assert empty.status_code == 422 and empty.json()["detail"].startswith("Choose at least one stage")
    assert "Unknown stages: ghost" in _add(client, stages=["ghost"]).json()["detail"]


def test_no_key_file_is_made_outside_development(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    monkeypatch.setattr(settings, "SECRETS_KEY", "")
    sealed = crypto.seal("default", "A", "value")  # made while the platform was in development
    monkeypatch.setattr(settings, "ENVIRONMENT", Environment.PRODUCTION)
    assert crypto.unseal("default", "A", sealed) == "value"
    crypto.key_file().unlink()
    with pytest.raises(crypto.SecretKeyError, match="Set SECRETS_KEY"):
        crypto.seal("default", "A", "value")
    assert not crypto.key_file().exists()


def test_a_step_reads_its_secret_in_another_event_loop_and_the_log_hides_it(client: TestClient) -> None:
    """ISS-0081: a worker runs each step in a new loop, and whatever the step logs must not show the value."""
    assert _add(client).status_code == 201

    async def step(job: Any) -> str:
        return runtime.step_secret("HF_TOKEN")

    async def api_process() -> None:  # the cached store's engine belongs to this loop
        await get_secret_store().list_secrets("default")

    async def worker_step() -> str:
        return str(await runtime.with_secrets(step)(_job("data_ingestion", {"token": "secret://HF_TOKEN"})))

    asyncio.run(api_process())
    assert [asyncio.run(worker_step()) for _ in range(2)] == [VALUE, VALUE]

    formatter = RedactingFormatter("%(message)s")
    try:
        raise ValueError(f"401 for {VALUE}")
    except ValueError:
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "GET ?t=%s", (VALUE,), sys.exc_info())
    text = formatter.format(record)
    assert VALUE not in text and "GET ?t=***" in text and "401 for ***" in text
