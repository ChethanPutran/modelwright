"""D22 phase 4a: contracts read from datasets and tokenizers, and the breaking / compatible / unchanged classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.core.pipeline.engine import lineage_status
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.storage import contracts
from backend.core.platform.storage.content_hash import content_sha256


def _csv(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_a_csv_contract_has_the_columns_and_coarse_types(tmp_path: Path) -> None:
    found = contracts.contract_of(_csv(tmp_path / "a.csv", "x,y,z,w\n1,2.5,a,\n3,4,b,true\n"), "data")
    assert found == {
        "type": "table",
        "columns": [
            {"name": "x", "dtype": "integer"},
            {"name": "y", "dtype": "number"},
            {"name": "z", "dtype": "text"},
            {"name": "w", "dtype": "boolean"},
        ],
    }


def test_jsonl_parquet_folder_and_image_contracts(tmp_path: Path) -> None:
    lines = tmp_path / "d.jsonl"
    lines.write_text('{"text": "hi", "n": 1}\n{"text": "yo", "n": 2}\n')
    assert contracts.contract_of(lines, "data") == {
        "type": "table",
        "columns": [{"name": "text", "dtype": "text"}, {"name": "n", "dtype": "integer"}],
    }
    import pandas as pd

    pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]}).to_parquet(tmp_path / "t.parquet")
    parquet = contracts.contract_of(tmp_path / "t.parquet", "data")
    assert parquet is not None and [c["dtype"] for c in parquet["columns"]] == ["integer", "number"]
    folder = tmp_path / "folder"
    folder.mkdir()
    _csv(folder / "rows.csv", "a\n1\n")
    assert contracts.contract_of(folder, "data") == contracts.contract_of(folder / "rows.csv", "data")
    images = tmp_path / "imgs"
    for name in ("cat", "dog"):
        (images / name).mkdir(parents=True)
        (images / name / "1.png").write_bytes(b"x")
    (images / "notes").mkdir()
    assert contracts.contract_of(images, "data") == {"type": "images", "classes": ["cat", "dog"]}


def test_a_tokenizer_contract_has_a_vocabulary_hash(tmp_path: Path) -> None:
    def tok(vocab: dict[str, int]) -> dict[str, Any] | None:
        folder = tmp_path / f"t{len(vocab)}"
        folder.mkdir(exist_ok=True)
        (folder / "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": vocab}, "added_tokens": [{"content": "<pad>", "special": True}]})
        )
        return contracts.contract_of(folder, "tokenizer")

    a, b = tok({"a": 0, "b": 1}), tok({"a": 0, "b": 1, "c": 2})
    assert a is not None and b is not None
    assert a["vocab_size"] == 2 and a["special_tokens"] == ["<pad>"] and a["vocab_sha256"] != b["vocab_sha256"]
    assert contracts.compare(a, b)["result"] == "breaking"
    assert contracts.compare(a, a)["result"] == "unchanged"


def test_unreadable_or_other_artifacts_have_no_contract(tmp_path: Path) -> None:
    assert contracts.contract_of(tmp_path / "missing", "data") is None
    assert contracts.contract_of(_csv(tmp_path / "bad.json", "{not json"), "data") is None
    assert contracts.contract_of(tmp_path, "model") is None


def _table(*columns: tuple[str, str]) -> dict[str, Any]:
    return {"type": "table", "columns": [{"name": n, "dtype": t} for n, t in columns]}


def test_table_changes_are_classified() -> None:
    base = _table(("a", "integer"), ("b", "text"))
    assert contracts.compare(base, base) == {"result": "unchanged", "reasons": []}
    added = contracts.compare(base, _table(("a", "integer"), ("b", "text"), ("c", "number")))
    assert added["result"] == "compatible" and "Column 'c' was added" in added["reasons"]
    assert contracts.compare(base, _table(("a", "integer")))["result"] == "breaking"  # b removed
    assert contracts.compare(base, _table(("a", "text"), ("b", "text")))["result"] == "breaking"  # retyped
    assert contracts.compare(base, _table(("a", "number"), ("b", "text")))["result"] == "compatible"  # widened
    assert contracts.compare(base, _table(("b", "text"), ("a", "integer")))["result"] == "breaking"  # reordered
    assert contracts.compare({"type": "images", "classes": ["a"]}, base)["result"] == "breaking"
    assert (
        contracts.compare({"type": "images", "classes": ["a"]}, {"type": "images", "classes": ["a", "b"]})["result"]
        == "breaking"
    )
    assert contracts.compare(None, base)["result"] is None


def _graph(contract: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "uri": "/d",
        "nodes": [{"uri": "/d", "kind": "data"}, {"uri": "/m", "kind": "model"}, {"uri": "/r", "kind": "report"}],
        "edges": [
            {"src": "/d", "dst": "/m", "src_sha256": "old", "src_contract": contract},
            {"src": "/m", "dst": "/r", "src_sha256": "m", "src_contract": None},
        ],
    }


def test_a_breaking_change_makes_the_model_invalid_and_what_came_after_stale() -> None:
    old = _table(("a", "integer"), ("b", "text"))
    now = {"/d": "new", "/m": "m"}
    broken = lineage_status.with_status(_graph(old), now, lambda *_: _table(("a", "integer")))
    status = {n["uri"]: n["status"] for n in broken["nodes"]}
    assert status["/m"] == "invalid" and status["/r"] == "stale"
    assert broken["edges"][0]["change"]["reasons"] == ["Column 'b' was removed"]
    fine = lineage_status.with_status(
        _graph(old), now, lambda *_: _table(("a", "integer"), ("b", "text"), ("c", "text"))
    )
    assert {n["uri"]: n["status"] for n in fine["nodes"]}["/m"] == "stale"  # still works, but it is different
    same_contract = lineage_status.with_status(_graph(old), now, lambda *_: old)
    assert {n["uri"]: n["status"] for n in same_contract["nodes"]}["/m"] == "stale"
    no_contract = lineage_status.with_status(_graph(None), now, lambda *_: old)
    assert {n["uri"]: n["status"] for n in no_contract["nodes"]}["/m"] == "stale" and "change" not in no_contract[
        "edges"
    ][0]


@pytest.mark.asyncio
async def test_a_run_records_the_contract_and_a_changed_dataset_is_classified(tmp_path: Path) -> None:
    data = _csv(tmp_path / "train.csv", "a,b\n1,x\n2,y\n")
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    step = {
        "node_id": "train",
        "name": "Train",
        "type": "model_training",
        "status": "completed",
        "resolved_inputs": {"dataset_config.dataset_path": str(data)},
        "input_hashes": {
            "dataset_config.dataset_path": {
                "kind": "data",
                "path": str(data),
                "sha256": content_sha256(data),
                "contract": contracts.contract_of(data, "data"),
            }
        },
        "outputs": {"model_path": str(tmp_path / "m1")},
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
    assert graph["edges"][0]["src_contract"]["columns"][1] == {"name": "b", "dtype": "text"}
    model = str(tmp_path / "m1")
    ok = lineage_status.with_status(graph, lineage_status.current_hashes({str(data)}), lineage_status.contract_now)
    assert {n["uri"]: n["status"] for n in ok["nodes"]}[model] == "current"
    _csv(data, "a\n1\n2\n3\n")  # a column was removed
    broken = lineage_status.with_status(graph, lineage_status.current_hashes({str(data)}), lineage_status.contract_now)
    assert {n["uri"]: n["status"] for n in broken["nodes"]}[model] == "invalid"
    _csv(data, "a,b,c,extra column\n1,x,1,1\n2,y,2,2\n3,z,3,3\n")
    wider = lineage_status.with_status(graph, lineage_status.current_hashes({str(data)}), lineage_status.contract_now)
    assert {n["uri"]: n["status"] for n in wider["nodes"]}[model] == "stale"


@pytest.mark.asyncio
async def test_a_step_refuses_a_model_whose_dataset_changed_in_a_breaking_way(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from backend.core.pipeline.engine.orchestrator import InvalidInputError, PipelineOrchestrator

    data = _csv(tmp_path / "train.csv", "a,b\n1,x\n2,y\n")
    model = str(tmp_path / "m1")
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    await store.save(
        {
            "execution_id": "r1",
            "pipeline_name": "p",
            "status": "completed",
            "started_at": "2026-12-18T10:00:00+00:00",
            "project_id": "default",
            "steps": [
                {
                    "node_id": "train",
                    "name": "Train",
                    "type": "model_training",
                    "status": "completed",
                    "resolved_inputs": {"dataset_config.dataset_path": str(data)},
                    "input_hashes": {
                        "dataset_config.dataset_path": {
                            "kind": "data",
                            "path": str(data),
                            "sha256": content_sha256(data),
                            "contract": contracts.contract_of(data, "data"),
                        }
                    },
                    "outputs": {"model_path": model},
                }
            ],
        }
    )
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator.run_store = store
    orchestrator.active_executions = {}

    def job(job_type: str, **meta: Any) -> Any:
        return SimpleNamespace(
            job_type=job_type, config=SimpleNamespace(model_path=model), metadata={"project_id": "default", **meta}
        )

    await orchestrator._check_model_input(job("evaluation"))  # unchanged: runs
    _csv(data, "a\n1\n2\n3\n")  # column b removed
    with pytest.raises(InvalidInputError, match="Column 'b' was removed"):
        await orchestrator._check_model_input(job("deployment"))
    await orchestrator._check_model_input(job("training"))  # not a model consumer
    await orchestrator._check_model_input(job("evaluation", allow_invalid_inputs=True))  # explicit override
    _csv(data, "a,b,c,more\n1,x,1,1\n2,y,2,2\n3,z,3,3\n")  # a column added: still allowed
    await orchestrator._check_model_input(job("batch_inference"))


@pytest.mark.asyncio
async def test_the_artifact_status_names_each_changed_input_and_why(tmp_path: Path) -> None:
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    data = _csv(tmp_path / "train.csv", "a,b\n1,x\n2,y\n")
    model = str(tmp_path / "m1")
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    await store.save(
        {
            "execution_id": "r1",
            "pipeline_name": "p",
            "status": "completed",
            "started_at": "2026-12-18T10:00:00+00:00",
            "project_id": "default",
            "steps": [
                {
                    "node_id": "train",
                    "name": "Train",
                    "type": "model_training",
                    "status": "completed",
                    "resolved_inputs": {"dataset_config.dataset_path": str(data)},
                    "input_hashes": {
                        "dataset_config.dataset_path": {
                            "kind": "data",
                            "path": str(data),
                            "sha256": content_sha256(data),
                            "contract": contracts.contract_of(data, "data"),
                        }
                    },
                    "outputs": {"model_path": model},
                }
            ],
        }
    )
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator.run_store = store
    orchestrator.active_executions = {}
    assert (await orchestrator.artifact_status(model, "default"))["status"] == "current"
    assert (await orchestrator.artifact_status(str(tmp_path / "unknown"), "default"))["changes"] == []
    _csv(data, "a\n1\n2\n3\n")
    found = await orchestrator.artifact_status(model, "default")
    assert found["status"] == "invalid"
    assert found["changes"] == [
        {"input": str(data), "status": "invalid", "result": "breaking", "reasons": ["Column 'b' was removed"]}
    ]


@pytest.mark.asyncio
async def test_the_remote_dispatcher_path_runs_the_preflight_check_first() -> None:
    from types import SimpleNamespace

    from backend.core.pipeline.engine.executor import PipelineExecutor

    sent: list[Any] = []

    class _Dispatcher:
        async def dispatch(self, node_type: str, job: Any) -> dict[str, Any]:
            sent.append(job)
            return {"ok": True}

    async def refuse(job: Any) -> None:
        raise ValueError("model is invalid")

    executor = PipelineExecutor(state_manager=SimpleNamespace())
    executor.set_node_dispatcher(_Dispatcher())
    await executor._invoke_handler("evaluation", lambda job: None, "job-1")
    assert sent == ["job-1"]  # no check set: the step is handed over
    executor.set_preflight(refuse)
    with pytest.raises(ValueError, match="invalid"):
        await executor._invoke_handler("evaluation", lambda job: None, "job-2")
    assert sent == ["job-1"]  # the refused step never reached a worker
