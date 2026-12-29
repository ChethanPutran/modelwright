"""Plugin kind ``tracker``: every finished run is handed to the trackers, masked, and a failing one breaks nothing."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from backend.core.engines.runs.models import Pipeline
from backend.core.pipeline.engine.orchestrator import ExecutionContext, PipelineOrchestrator
from backend.core.platform.trackers import TRACKERS, Tracker, add_tracker, masked


class _State:
    """The state manager's part the end of a run uses."""

    async def save_state(self, *_: Any) -> None: ...

    async def append_log(self, *_: Any) -> None: ...

    async def cleanup_checkpoints(self, *_: Any) -> None: ...


def _run(
    monkeypatch: pytest.MonkeyPatch, execute: Callable[..., Any], log_run: Callable[[dict[str, Any]], None]
) -> str:
    """Run an empty pipeline through the orchestrator with one tracker; returns the run's status."""
    monkeypatch.setitem(TRACKERS, "fake", Tracker("fake", "Fake", log_run))

    async def scenario() -> str:
        orchestrator = PipelineOrchestrator()
        orchestrator.state_manager = _State()  # type: ignore[assignment]
        monkeypatch.setattr(orchestrator.pipeline_executor, "execute_pipeline", execute)
        context = ExecutionContext(uuid4(), Pipeline(name="retina"), None, None, datetime.now(UTC))
        orchestrator.active_executions[context.execution_id] = context
        await orchestrator._execute_pipeline_async(context.execution_id, context.pipeline, context)
        await asyncio.gather(*orchestrator._execution_tasks)
        return context.status

    return asyncio.run(scenario())


def test_a_finished_run_is_handed_over_once_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[dict[str, Any], bool]] = []

    async def execute(**_: Any) -> dict[str, Any]:
        return {"status": "completed"}

    _run(monkeypatch, execute, lambda run: seen.append((run, threading.current_thread() is threading.main_thread())))
    [(run, on_the_loop)] = seen
    assert run["status"] == "completed" and run["pipeline_name"] == "retina" and run["ended_at"]
    assert not on_the_loop


def test_a_failed_run_is_handed_over_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    async def execute(**_: Any) -> dict[str, Any]:
        raise RuntimeError("GET https://me:pa55@host/x failed")

    assert _run(monkeypatch, execute, seen.append) == "failed"
    assert seen[0]["status"] == "failed" and "pa55" not in str(seen[0])


def test_a_tracker_that_fails_does_not_change_the_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def execute(**_: Any) -> dict[str, Any]:
        return {"status": "completed"}

    def down(run: dict[str, Any]) -> None:
        raise ConnectionError("no answer from http://me:pa55@tracker")

    assert _run(monkeypatch, execute, down) == "completed"
    assert "was not copied to Fake" in caplog.text and "pa55" not in caplog.text


def test_every_text_of_a_run_is_masked() -> None:
    run = {"steps": [{"settings": {"token": "s3cret", "nested": {"urls": ("x/s3cret", 1)}}}], "nodes": 2}
    assert masked(run, lambda text: text.replace("s3cret", "***")) == {
        "steps": [{"settings": {"token": "***", "nested": {"urls": ["x/***", 1]}}}],
        "nodes": 2,
    }


def test_two_trackers_cannot_share_an_id() -> None:
    undo = add_tracker(Tracker("twice", "Twice", lambda run: None))
    try:
        with pytest.raises(ValueError, match="already registered"):
            add_tracker(Tracker("twice", "Again", lambda run: None))
    finally:
        undo()
    assert "twice" not in TRACKERS
