"""ISS-0604: secrets and URL credentials never reach stored log lines, run snapshots or the live updates."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from backend.core.engines.runs.models import Pipeline
from backend.core.pipeline.engine import orchestrator as module
from backend.core.pipeline.engine.orchestrator import ExecutionContext, PipelineOrchestrator
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.secrets import redaction
from backend.core.tenancy.secrets.store import get_secret_store, reset_secret_store

VALUE = "hf_super-secret-value-123"
PROJECT = "default"


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)
    monkeypatch.setattr(settings, "SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode())
    monkeypatch.setattr(redaction, "_values", {})
    return url


async def _add(name: str, value: str) -> None:
    await get_secret_store().create(PROJECT, name, value, "project", None, "Project", ["training"], ("u", "U"))


class _State:
    """The state manager's part these tests use."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    async def append_log(self, execution_id: Any, line: str) -> None:
        self.lines.append(line)


def test_a_steps_message_and_error_are_stored_and_sent_without_the_secret(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict[str, Any]] = []

    async def broadcast(envelope: dict[str, Any]) -> None:
        sent.append(envelope)

    monkeypatch.setattr(module.manager, "broadcast_to_all_clients", broadcast)

    async def scenario() -> tuple[list[str], dict[str, Any], list[str]]:
        await _add("HF_TOKEN", VALUE)
        orchestrator = PipelineOrchestrator()
        orchestrator.run_store = RunStore(database)
        await orchestrator.run_store.start()
        state = _State()
        orchestrator.state_manager = state  # type: ignore[assignment]
        context = ExecutionContext(uuid4(), Pipeline(name="p"), None, None, datetime.now(UTC))
        context.project_id, context.status = PROJECT, "failed"
        context.error = f"401 for token {VALUE}"
        orchestrator.active_executions[context.execution_id] = context
        text = f"GET https://me:pa55@host/x?token={VALUE} failed"
        await orchestrator._emit_execution_update(
            {"execution_id": context.execution_id, "message": text, "error": text, "pipeline_status": "failed"}
        )
        stored = await orchestrator.run_store.logs(str(context.execution_id))
        snapshot = await orchestrator.run_store.get(str(context.execution_id)) or {}
        await orchestrator.run_store.close()
        await reset_secret_store()
        return stored, snapshot, state.lines

    stored, snapshot, live = asyncio.run(scenario())
    everything = json.dumps([stored, snapshot, live, sent], default=str)
    assert VALUE not in everything and "pa55" not in everything
    assert "GET https://***@host/x?token=*** failed" in stored[0]
    assert snapshot["error"] == "401 for token ***"


def test_rotated_values_stay_hidden_and_short_ones_do_not_blank_words(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(redaction, "REFRESH_SECONDS", 0.0)

    async def scenario() -> str:
        await _add("TOKEN", "first-value")
        await _add("FLAG", "on")
        await _add("KEY_FILE", '{\n  "private_key": "abcdef"\n}')
        await redaction.redactor_for(PROJECT)
        await get_secret_store().rotate(PROJECT, "TOKEN", "second-value")
        redact = await redaction.redactor_for(PROJECT)
        await reset_secret_store()
        return redact('first-value second-value on "private_key": "abcdef"')

    assert asyncio.run(scenario()) == "*** *** on ***"


def test_a_secret_sealed_with_another_key_does_not_stop_the_others(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> str:
        await _add("OLD", "sealed-before")
        monkeypatch.setattr(settings, "SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode())
        await _add("NEW", VALUE)
        redact = await redaction.redactor_for(PROJECT)
        await reset_secret_store()
        return redact(f"token {VALUE}")

    assert asyncio.run(scenario()) == "token ***"


def test_a_refused_runs_reason_is_stored_without_the_secret(database: str) -> None:
    async def scenario() -> str:
        await _add("HF_TOKEN", VALUE)
        orchestrator = PipelineOrchestrator()
        orchestrator.run_store = RunStore(database)
        await orchestrator.run_store.start()
        run_id = await orchestrator.record_refused_run({"name": "p", "nodes": []}, f"bad value {VALUE}", PROJECT)
        stored = [await orchestrator.run_store.get(str(run_id)), await orchestrator.run_store.logs(str(run_id))]
        await orchestrator.run_store.close()
        await reset_secret_store()
        return json.dumps(stored, default=str)

    text = asyncio.run(scenario())
    assert "bad value ***" in text and VALUE not in text
