"""ISS-0004: pipeline-run history survives a restart (SQLite here; Postgres through RUN_STORE_URL)."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event

from backend.core.pipeline.engine.run_store import INTERRUPTED, RunStore


def _run(execution_id: str, status: str, started: str, **extra: Any) -> dict[str, Any]:
    return {
        "execution_id": execution_id,
        "pipeline_name": f"p-{execution_id}",
        "status": status,
        "started_at": started,
        "ended_at": None,
        "steps": [{"node_id": "n1", "status": status}],
        **extra,
    }


@pytest.mark.asyncio
async def test_runs_are_kept_newest_first_and_unfinished_ones_become_interrupted(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    store = RunStore(url)
    await store.start()
    await store.save(_run("a", "completed", "2026-12-18T10:00:00+00:00"))
    await store.save(_run("b", "running", "2026-12-18T11:00:00+00:00"))
    await store.save(_run("b", "running", "2026-12-18T11:00:00+00:00", completed_nodes=["n1"]))  # update in place
    await store.save(_run("c", "failed", "2026-12-18T09:00:00+00:00", error="boom"))
    assert [r["execution_id"] for r in await store.list(10)] == ["b", "a", "c"]
    assert [r["execution_id"] for r in await store.list(10, exclude={"b"})] == ["a", "c"]
    assert (await store.get("b"))["completed_nodes"] == ["n1"]
    await store.close()

    restarted = RunStore(url)  # a new server process
    assert await restarted.start() == 1
    runs = {r["execution_id"]: r for r in await restarted.list(10)}
    assert runs["b"]["status"] == INTERRUPTED and runs["b"]["ended_at"]
    # ISS-0253: the interrupted run's steps do not read "running" for ever, and its pause is cleared
    one = await restarted.get("b")
    assert one is not None and one["ended_at"] and one["control"] is None
    assert [s["status"] for s in one["steps"]] == ["cancelled"] and runs["a"]["steps"][0]["status"] == "completed"
    assert runs["a"]["status"] == "completed" and runs["c"]["error"] == "boom"
    assert await restarted.delete("c") and not await restarted.delete("c")
    await restarted.close()


@pytest.mark.asyncio
async def test_orchestrator_merges_memory_and_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    await store.save(_run("old", "completed", "2026-12-17T10:00:00+00:00"))
    await store.save(_run("live", "running", "2026-12-18T10:00:00+00:00"))  # stale copy of a live run
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator.run_store = store
    live = _run("live", "running", "2026-12-18T10:00:00+00:00", completed_nodes=["n1"])
    monkeypatch.setattr(orchestrator, "list_executions", lambda limit=20, project_id=None: [live])
    runs = await orchestrator.list_executions_with_history(10)
    assert [r["execution_id"] for r in runs] == ["live", "old"]
    assert runs[0] is live and runs[1]["stored"] is True
    await store.close()


@pytest.mark.asyncio
async def test_a_save_that_is_cancelled_does_not_keep_the_database_locked(tmp_path: Path) -> None:
    """Stopping a run cancels the save under way. Cancelled inside a bulk insert, it kept its lock until Python's next
    garbage collection, and the run stayed "running" because its last save could not be written (ISS-0647)."""
    db = tmp_path / "runs.db"
    store = RunStore(f"sqlite+aiosqlite:///{db}")
    await store.start()
    other = sqlite3.connect(db, timeout=0.5, isolation_level=None)
    series = [{"step": n, "loss": 1.0} for n in range(2000)]
    step = {"node_id": "n1", "status": "running", "metric_series": series}
    inserting = asyncio.Event()
    engine = store._engine.sync_engine

    def on_statement(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        if statement.startswith("INSERT INTO step_metrics"):
            inserting.set()

    event.listen(engine, "before_cursor_execute", on_statement)
    gc.disable()  # a collection would hide the leak
    try:
        for attempt in range(12):  # at a different point of the insert each time
            inserting.clear()
            save = asyncio.create_task(store.save({"execution_id": "r1", "status": "running", "steps": [step]}))
            await inserting.wait()
            await asyncio.sleep(attempt * 0.0005)
            save.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await save
            await asyncio.sleep(0.05)
            other.execute("begin immediate")  # "database is locked" while the cancelled save holds it
            other.execute("rollback")
        await store.save({"execution_id": "r1", "status": "completed", "steps": []})
        saved = await store.get("r1")
        assert saved is not None and saved["status"] == "completed"
    finally:
        gc.enable()
        other.close()
        await store.close()
