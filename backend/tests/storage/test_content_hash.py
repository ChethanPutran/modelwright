"""Content hashes of step inputs and the run environment (ISS-0093, ISS-0111): stable, order-independent, cached."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

from backend.common.enums import NodeType
from backend.common.job_models import PreprocessingJob
from backend.core.engines.runs.models import Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.platform import environment
from backend.core.platform.storage import artifact_store, content_hash, step_artifacts
from backend.core.platform.storage.artifact_store import LocalArtifactStore


@pytest.fixture(autouse=True)
def _empty_cache() -> None:
    content_hash.clear_cache()


def _folder(root: Path, files: dict[str, bytes]) -> Path:
    for name, body in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(body)
    return root


def test_file_hash_is_the_sha256_of_its_bytes_and_stable_across_runs(tmp_path: Path) -> None:
    data = tmp_path / "train.jsonl"
    data.write_bytes(b'{"text": "a"}\n' * 1000)
    first = content_hash.content_sha256(data)
    content_hash.clear_cache()
    assert first == content_hash.content_sha256(data) == hashlib.sha256(data.read_bytes()).hexdigest()


def test_file_hash_changes_when_the_file_changes(tmp_path: Path) -> None:
    data = tmp_path / "train.jsonl"
    data.write_bytes(b"one")
    before = content_hash.content_sha256(data)
    data.write_bytes(b"two")
    os.utime(data, ns=(1, 1))  # a different mtime, as a real edit has
    assert content_hash.content_sha256(data) != before


def test_folder_hash_does_not_depend_on_creation_order_but_on_names_and_contents(tmp_path: Path) -> None:
    files = {"a.txt": b"alpha", "sub/b.txt": b"beta", "c.bin": b"\x00\x01"}
    forward = _folder(tmp_path / "one", files)
    backward = _folder(tmp_path / "two", dict(reversed(list(files.items()))))
    assert content_hash.content_sha256(forward) == content_hash.content_sha256(backward)

    renamed = _folder(tmp_path / "three", {**{k: v for k, v in files.items() if k != "a.txt"}, "z.txt": b"alpha"})
    edited = _folder(tmp_path / "four", {**files, "a.txt": b"ALPHA"})
    assert content_hash.content_sha256(renamed) != content_hash.content_sha256(forward)
    assert content_hash.content_sha256(edited) != content_hash.content_sha256(forward)


def test_missing_path_has_no_hash(tmp_path: Path) -> None:
    assert content_hash.content_sha256(tmp_path / "nothing") is None


def test_cache_avoids_rehashing_an_unchanged_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []
    real = content_hash._hash_file_uncached

    def counting(path: Path) -> str:
        calls.append(path)
        return real(path)

    monkeypatch.setattr(content_hash, "_hash_file_uncached", counting)
    folder = _folder(tmp_path / "model", {"config.json": b"{}", "weights.bin": b"w" * 4096})
    first = content_hash.content_sha256(folder)
    assert content_hash.content_sha256(folder) == first and len(calls) == 2
    (folder / "config.json").write_bytes(b'{"x": 1}')
    os.utime(folder / "config.json", ns=(2, 2))
    assert content_hash.content_sha256(folder) != first and len(calls) == 3  # only the changed file again


def test_resolver_lists_input_fields_and_the_hook_hashes_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(artifact_store, "_STORE", LocalArtifactStore())
    raw = tmp_path / "raw.json"
    raw.write_text('[{"text": "hello"}]')
    prep = PreprocessingJob()
    p = Pipeline(name="hashing")
    p.add_node(PipelineNode(id="collect", name="collect", type=NodeType.DATA_INGESTION, job=None))
    p.add_node(PipelineNode(id="prep", name="prep", type=NodeType.DATA_PROCESSING, job=prep))
    p.add_edge(PipelineEdge(source="collect", target="prep"))
    p.nodes["collect"].metadata["output"] = {"output_path": str(raw)}
    resolve_job_inputs(prep, p, "prep")
    assert prep.metadata["hash_inputs"] == {"config.input_path": "data"}

    async def handler(job: Any) -> dict[str, Any]:
        return {"output_path": str(tmp_path / "clean")}

    result = asyncio.run(step_artifacts.with_artifacts(handler)(prep))
    expected = {"kind": "data", "path": str(raw), "sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}
    expected["contract"] = {"type": "table", "columns": [{"name": "text", "dtype": "text"}]}
    assert result["input_hashes"] == {"config.input_path": expected}
    assert prep.metadata["input_hashes"] == result["input_hashes"]  # kept on the job for a step that fails


def test_hook_skips_inputs_that_are_not_local_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(artifact_store, "_STORE", LocalArtifactStore())
    prep = PreprocessingJob()
    prep.config.input_path = "org/hub-model"
    prep.metadata["hash_inputs"] = {"config.input_path": "data"}

    async def handler(job: Any) -> dict[str, Any]:
        return {"output_path": "/somewhere"}

    assert asyncio.run(step_artifacts.with_artifacts(handler)(prep)) == {"output_path": "/somewhere"}


def test_environment_records_python_packages_device_and_code_version(monkeypatch: pytest.MonkeyPatch) -> None:
    environment._process_environment.cache_clear()
    monkeypatch.setattr(environment.settings, "BUILD_COMMIT", "0123456789abcdef")
    try:
        captured = environment.capture_environment()
    finally:
        environment._process_environment.cache_clear()
    assert captured.code_version == "0123456789abcdef" and captured.code_version_source == "build"
    assert captured.python.count(".") == 2 and set(captured.packages) == set(environment.RECORDED_PACKAGES)
    assert captured.packages["torch"] and captured.device in ("cpu", "cuda")
    assert environment.short_commit(captured.code_version, captured.code_version_source) == "0123456"
    assert environment.describe_environment(captured).startswith(f"Python {captured.python} · torch ")
