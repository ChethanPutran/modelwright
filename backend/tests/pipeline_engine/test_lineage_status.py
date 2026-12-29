"""D22 phase 3: lineage edges record the content hash of their input, and an impact view says what is out of date."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.core.pipeline.engine import lineage_status
from backend.core.pipeline.engine.run_store import RunStore, step_input_hashes


def _graph(*edges: tuple[str, str, str | None]) -> dict[str, Any]:
    uris = sorted({u for s, d, _ in edges for u in (s, d)})
    return {
        "uri": edges[0][0],
        "nodes": [{"uri": u, "kind": "data"} for u in uris],
        "edges": [{"src": s, "dst": d, "src_sha256": h} for s, d, h in edges],
    }


def test_classify() -> None:
    assert lineage_status.classify("a", "a") == "current"
    assert lineage_status.classify("a", "b") == "stale"
    assert lineage_status.classify(None, "b") == "unknown"
    assert lineage_status.classify("a", None) == "unknown"


def test_a_changed_input_makes_everything_made_from_it_stale() -> None:
    graph = _graph(("/d/clean", "/m/1", "h1"), ("/m/1", "/r/1", "m1"), ("/t/tok", "/m/1", "t1"))
    now = {"/d/clean": "h2", "/m/1": "m1", "/t/tok": "t1"}  # only the dataset changed
    out = lineage_status.with_status(graph, now)
    status = {n["uri"]: n["status"] for n in out["nodes"]}
    assert status["/m/1"] == "stale" and status["/r/1"] == "stale"  # the evaluation inherits the model's staleness
    assert status["/d/clean"] == "current"
    changed = {n["uri"]: n["changed_inputs"] for n in out["nodes"]}
    assert changed["/m/1"] == ["/d/clean"] and changed["/r/1"] == ["/d/clean"]
    assert [e["status"] for e in out["edges"]] == ["stale", "current", "current"]


def test_nothing_changed_is_current_and_unhashed_inputs_are_unknown() -> None:
    graph = _graph(("/d/a", "/m/1", "h"), ("/d/b", "/m/1", None))
    out = lineage_status.with_status(graph, {"/d/a": "h", "/d/b": "x"})
    assert {n["uri"]: n["status"] for n in out["nodes"]}["/m/1"] == "unknown"
    out = lineage_status.with_status(_graph(("/d/a", "/m/1", "h")), {"/d/a": "h"})
    assert {n["uri"]: n["status"] for n in out["nodes"]}["/m/1"] == "current"
    assert all(n["changed_inputs"] == [] for n in out["nodes"])


def test_a_pinned_graph_revision_is_always_current() -> None:
    graph = _graph(("/d/a", "/m/1", "h"), ("mg_1@sha256:r1", "/m/1", None), ("mg_1", "/m/2", None))
    graph["nodes"] = [{**n, "kind": "model_graph" if n["uri"].startswith("mg_") else n.get("kind")} for n in graph["nodes"]]
    status = {n["uri"]: n["status"] for n in lineage_status.with_status(graph, {"/d/a": "h"})["nodes"]}
    assert status["/m/1"] == "current" and status["/m/2"] == "unknown"  # a graph without its revision may have changed


def test_stale_beats_unknown() -> None:
    graph = _graph(("/d/a", "/m/1", "h"), ("/d/b", "/m/1", None))
    out = lineage_status.with_status(graph, {"/d/a": "changed", "/d/b": "x"})
    assert {n["uri"]: n["status"] for n in out["nodes"]}["/m/1"] == "stale"


def test_current_hashes_read_local_files_and_skip_other_artifacts(tmp_path: Path) -> None:
    data = tmp_path / "data.csv"
    data.write_text("a,b\n1,2\n")
    found = lineage_status.current_hashes({str(data), "graph:abc", "http://localhost:9001", str(tmp_path / "missing")})
    assert found[str(data)] and found["graph:abc"] is None and found["http://localhost:9001"] is None
    assert found[str(tmp_path / "missing")] is None
    first = found[str(data)]
    data.write_text("a,b\n1,333\n")
    assert lineage_status.current_hashes({str(data)})[str(data)] != first


def test_step_input_hashes_map_wired_inputs_to_their_hash() -> None:
    step = {
        "resolved_inputs": {"dataset_config.dataset_path": "/d/clean", "config.tokenizer_path": "/t/tok"},
        "input_hashes": {"dataset_config.dataset_path": {"kind": "data", "path": "/d/clean", "sha256": "h1"}},
    }
    assert step_input_hashes(step) == {"/d/clean": "h1"}  # the tokenizer was not hashed
    assert step_input_hashes({}) == {}


@pytest.mark.asyncio
async def test_stored_edges_carry_the_input_hash_and_the_step_fingerprint(tmp_path: Path) -> None:
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    data = tmp_path / "clean"
    data.mkdir()
    (data / "x.txt").write_text("one")
    from backend.core.platform.storage.content_hash import content_sha256

    sha = content_sha256(data)
    step = {
        "node_id": "train",
        "name": "Train",
        "type": "model_training",
        "status": "completed",
        "resolved_inputs": {"dataset_config.dataset_path": str(data)},
        "input_hashes": {"dataset_config.dataset_path": {"kind": "data", "path": str(data), "sha256": sha}},
        "outputs": {"model_path": str(tmp_path / "m1")},
        "fingerprint": "f" * 64,
    }
    await store.save(
        {
            "execution_id": "r1",
            "pipeline_name": "p",
            "status": "completed",
            "started_at": "2026-12-18T10:00:00+00:00",
            "project_id": "default",
            "steps": [step],
        }
    )
    graph = await store.lineage(str(data), "default", "down", 5)
    assert graph["edges"][0]["src_sha256"] == sha and graph["edges"][0]["fingerprint"] == "f" * 64
    now = lineage_status.current_hashes({str(data)})
    clean = lineage_status.with_status(graph, now)
    assert {n["uri"]: n["status"] for n in clean["nodes"]}[str(tmp_path / "m1")] == "current"
    (data / "x.txt").write_text("two and more")  # the dataset is rebuilt with other content
    changed = lineage_status.with_status(graph, lineage_status.current_hashes({str(data)}))
    assert {n["uri"]: n["status"] for n in changed["nodes"]}[str(tmp_path / "m1")] == "stale"


@pytest.mark.asyncio
async def test_the_impact_view_hashes_only_paths_a_run_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    hashed: list[set[str]] = []
    real = lineage_status.current_hashes
    monkeypatch.setattr(lineage_status, "current_hashes", lambda uris: hashed.append(set(uris)) or real(uris))
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator.run_store = store
    orchestrator.active_executions = {}
    secret = tmp_path / "not_in_any_run.txt"
    secret.write_text("x")
    result = await orchestrator.impact(str(secret), "default")
    assert result["edges"] == [] and hashed == [set()]
