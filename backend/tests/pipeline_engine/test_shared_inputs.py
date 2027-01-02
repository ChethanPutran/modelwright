"""A step's own input files go to the artifact store before a shared worker runs it (ISS-0737)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.core.pipeline.engine.shared_inputs import share_inputs
from backend.core.platform.config import settings
from backend.core.platform.storage.artifact_store import LocalArtifactStore


class Recorder:
    def __init__(self) -> None:
        self.put_calls: list[tuple[Path, str]] = []

    def put(self, local: Path, prefix: str) -> str:
        self.put_calls.append((local, prefix))
        return f"s3://bucket/{prefix}"

    def open_local(self, uri: str) -> Path:
        raise NotImplementedError


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [tmp_path])
    data = tmp_path / "train.jsonl"
    data.write_text("{}", encoding="utf-8")
    config = SimpleNamespace(input_path=str(data), model="gpt2", tokenizer="/etc/hostname", wired=str(data))
    fields = ["config.input_path", "config.model", "config.tokenizer", "config.wired"]
    return SimpleNamespace(
        config=config,
        metadata={
            "execution_id": "e1",
            "node_id": "clean",
            "hash_inputs": dict.fromkeys(fields, "raw_data"),
            "input_artifacts": {"config.wired": "s3://bucket/from-an-earlier-step"},
        },
    )


def test_only_the_steps_own_readable_files_are_sent(job: SimpleNamespace) -> None:
    store = Recorder()
    asyncio.run(share_inputs(job, store))

    sent = Path(job.config.input_path)
    assert store.put_calls == [(sent, "runs/e1/clean/inputs/config.input_path")]  # not a name, a wired input or /etc
    assert job.metadata["input_artifacts"] == {
        "config.input_path": "s3://bucket/runs/e1/clean/inputs/config.input_path",
        "config.wired": "s3://bucket/from-an-earlier-step",
    }


def test_a_local_store_sends_nothing(job: SimpleNamespace) -> None:
    asyncio.run(share_inputs(job, LocalArtifactStore()))
    assert list(job.metadata["input_artifacts"]) == ["config.wired"]
