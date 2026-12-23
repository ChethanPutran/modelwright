"""Data-pipeline previews in a child process with a hard time limit (ISS-0159)."""

from __future__ import annotations

import json
import multiprocessing
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import PreviewTimeout
from backend.core.features.data_pipelines.preview_worker import PREVIEW_SETTINGS, PreviewJob, run_preview
from backend.core.platform.config import settings
from data_pipelines.test_engine import image_document, image_folder, upload_folder


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatasetStore:
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path))
    return DatasetStore(tmp_path / "uploads", 2**22)


def _job(store: DatasetStore, tmp_path: Path, node_id: str) -> PreviewJob:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    return PreviewJob(
        document=image_document(dataset_id),
        node_id=node_id,
        project_id="default",
        sample_rows=50,
        datasets_root=str(store.root),
        datasets_max_bytes=store.max_bytes,
        files_dir=str(tmp_path / "previews" / "pv_1"),
        preview_id="pv_1",
        now=datetime.now(UTC),
        settings={name: getattr(settings, name) for name in PREVIEW_SETTINGS},
    )


def test_a_preview_runs_in_a_child_process_with_the_parents_settings(store: DatasetStore, tmp_path: Path) -> None:
    result = run_preview(_job(store, tmp_path, "resize"))
    assert result["preview_id"] == "pv_1" and result["samples"]
    assert all((tmp_path / "previews" / "pv_1" / s["after_file"]).is_file() for s in result["samples"])
    assert not [d for d in result["diagnostics"] if d["severity"] == "error"]


def test_a_preview_over_its_hard_limit_is_killed(store: DatasetStore, tmp_path: Path) -> None:
    started = time.monotonic()
    # 0.05 s is less than the child needs to start, so it is still working when the limit passes.
    with pytest.raises(PreviewTimeout, match="was stopped"):
        run_preview(_job(store, tmp_path, "resize"), hard_limit_seconds=0.05)
    assert time.monotonic() - started < 10
    assert not [p for p in multiprocessing.active_children() if p.name == "preview-pv_1"]


FOLDER_PLUGIN = """
from backend.core.features.data_pipelines.frameworks import DataFramework

MANIFEST = {"name": "fake-frames", "version": "1.0.0", "kinds": ["data_framework"]}


def register(context):
    context.register_data_framework(DataFramework("fake", "Fake", supports=lambda step: False))
"""


def test_a_preview_can_use_a_framework_a_plugin_adds(
    store: DatasetStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child is a fresh interpreter: it loads the enabled plugins itself, without writing their state (ISS-0554)."""
    plugin = tmp_path / "plugins" / "fake-frames"
    plugin.mkdir(parents=True)
    (plugin / "plugin.json").write_text(json.dumps({"name": "fake-frames", "version": "1.0.0", "kinds": ["data_framework"]}))
    (plugin / "plugin.py").write_text(FOLDER_PLUGIN)
    state = tmp_path / "plugins" / "state.json"
    state.write_text(json.dumps({"fake-frames": {"enabled": True, "approved": []}}))
    monkeypatch.setattr(settings, "PLUGINS_ALLOW_DIRECTORY", True)
    job = _job(store, tmp_path, "resize")
    job = replace(job, document={**job.document, "framework": "fake"})
    before = state.read_text()

    result = run_preview(job)

    assert result["samples"] and not [d for d in result["diagnostics"] if d["severity"] == "error"]
    assert state.read_text() == before
