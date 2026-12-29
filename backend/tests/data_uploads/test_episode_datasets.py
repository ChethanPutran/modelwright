"""Datasets of recorded episodes: both layouts recognised, listed, replayed, charted and checked; damaged uploads
answered as such; and the plugins' stages keeping their episodes as a dataset and learning from one."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from first_party_plugins import registered
from PIL import Image

from backend.api.routes import datasets as routes
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets import demonstrations, eda, episode_sets, episode_steps, explorer
from backend.core.engines.datasets.store import DatasetError, DatasetStore
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext


def _steps(folder: Path, picture: bool = True) -> Path:
    meta = episode_steps.EpisodesMeta("gridworld", {}, "random", [2], {"kind": "discrete", "size": 4})
    writer = episode_steps.EpisodeWriter(folder, meta)
    for episode, length in enumerate((3, 2, 2)):
        for t in range(length):
            writer.step(episode, t, [min(episode, 1), t], t, 0.5, t == length - 1 and episode == 0, False)
        writer.end_episode(episode_steps.EpisodeSummary(episode, episode, 0.5 * length, length, episode == 0))
    writer.close()
    if picture:
        file = folder / episode_steps.FRAMES_DIR / "0" / "1.png"
        file.parent.mkdir(parents=True)
        Image.new("RGB", (4, 4), (9, 8, 7)).save(file)
    return folder


def _demos(folder: Path) -> Path:
    cameras = {"top": [6, 6], "wrist": [4, 4]}
    meta = demonstrations.DemoMeta(
        "arm", "simulation:arm", 10.0, cameras, ["x", "y"], {"kind": "continuous", "size": 1}
    )
    writer = demonstrations.DemoWriter(folder, meta)
    for episode in range(2):
        images = {
            name: np.stack([np.full((side, side, 3), 10 * t + i, np.uint8) for t in range(5)])
            for i, (name, (side, _)) in enumerate(cameras.items())
        }
        reward = np.ones(5) if episode == 0 else None
        writer.add("push it", np.full((5, 2), episode), np.arange(5).reshape(5, 1), images, reward, episode == 0)
    writer.close()
    return folder


@pytest.fixture
def store(tmp_path: Path) -> DatasetStore:
    return DatasetStore(tmp_path / "uploads", 2**26)


@pytest.fixture
def client(store: DatasetStore) -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_dataset_controller] = lambda: DatasetController(store)
    return TestClient(app)


def _keep(store: DatasetStore, make: Any) -> dict[str, Any]:
    return store.create("recorded", "default", lambda folder: make(folder / "data"))


def test_an_uploaded_folder_of_episodes_is_listed_and_replayed(client: TestClient, tmp_path: Path) -> None:
    folder, archive = _steps(tmp_path / "walks"), io.BytesIO()
    with zipfile.ZipFile(archive, "w") as out:
        for file in folder.rglob("*"):
            if file.is_file():
                out.write(file, Path("walks") / file.relative_to(folder))
    made = client.post("/datasets/upload", files={"file": ("walks.zip", archive.getvalue())}).json()
    assert (made["kind"], made["kind_label"]) == ("episodes", "Episodes")
    base = f"/datasets/{made['id']}"
    summary = client.get(base).json()
    assert (summary["modality"], summary["item_count"]) == ("episodes", 3)

    page = client.get(f"{base}/episodes?limit=2").json()
    assert page["environment"] == "gridworld" and page["source"] == "random policy" and page["cameras"] == []
    assert [(e["length"], e["total_return"], e["finished"]) for e in page["items"]] == [(3, 1.5, True), (2, 1.0, False)]
    rest = client.get(f"{base}/episodes?limit=2&cursor={page['next_cursor']}").json()
    assert [e["episode"] for e in rest["items"]] == [2] and rest["next_cursor"] is None

    episode = client.get(f"{base}/episodes/0").json()
    assert [s["action"] for s in episode["steps"]] == [0, 1, 2] and episode["steps"][1]["observation"] == [0, 1]
    urls = [s["frame_url"] for s in episode["steps"]]
    assert urls[0] is None and urls[1].endswith(f"{base}/episodes/0/frames/1")
    assert client.get(f"{base}/episodes/0/frames/1").content[:4] == b"\x89PNG"
    for missing in ("9", "0/frames/0", "0/frames/99"):
        assert client.get(f"{base}/episodes/{missing}").status_code == 404
    assert client.get(f"{base}/episodes?cursor=x").status_code == 422


def test_demonstrations_show_every_camera_side_by_side(client: TestClient, store: DatasetStore) -> None:
    made = _keep(store, _demos)
    assert made["kind"] == "demonstrations"
    base = f"/datasets/{made['id']}"
    page = client.get(f"{base}/episodes").json()
    assert page["cameras"] == ["top", "wrist"] and page["items"][0]["instruction"] == "push it"
    assert [e["total_return"] for e in page["items"]] == [5.0, None], "no rewards is not a return of 0"
    assert client.get(f"{base}/episodes/1").json()["steps"][4]["action"] == [4.0]
    picture = Image.open(io.BytesIO(client.get(f"{base}/episodes/0/frames/3").content))
    assert (
        picture.size == (10, 6)
        and picture.getpixel((0, 0)) == (30, 30, 30)
        and picture.getpixel((7, 0)) == (31, 31, 31)
    )
    assert client.get(f"{base}/episodes/0/frames/5").status_code == 404


@pytest.mark.parametrize("make", [_steps, _demos])
def test_statistics_charts_and_checks_describe_the_episodes(store: DatasetStore, make: Any) -> None:
    meta = _keep(store, make)
    stats = explorer.dataset_statistics(meta)
    assert [h["id"] for h in stats["histograms"]] == ["return", "length"] and stats["warnings"] == []
    assert len(eda.eda(meta)["charts"]) == 2
    checks = {c["id"]: c["count"] for c in explorer.quality_checks(meta)}
    copies = 1 if make is _steps else 0  # episodes 1 and 2 of _steps hold the same steps
    assert checks["duplicate_episodes"] == copies and checks["unfinished_episodes"] == (2 if make is _steps else 1)


def test_versions_differ_by_episode(store: DatasetStore) -> None:
    older, newer = _keep(store, _demos), _keep(store, _demos)
    raw = json.loads((Path(newer["path"]) / demonstrations.META_FILE).read_text())
    raw["episodes"].pop()
    (Path(newer["path"]) / demonstrations.META_FILE).write_text(json.dumps(raw))
    diff = explorer.version_diff(newer, older)
    assert (diff["rows_added"], diff["rows_removed"], diff["rows_changed"]) == (0, 1, 0)


def test_a_table_has_no_episodes(client: TestClient) -> None:
    made = client.post("/datasets/upload", files={"file": ("t.csv", b"a,b\n1,2\n")}).json()
    assert client.get(f"/datasets/{made['id']}/episodes").status_code == 404


def test_a_damaged_upload_is_an_answer_not_a_crash(client: TestClient, store: DatasetStore) -> None:
    def broken(folder: Path) -> Path:
        _demos(folder)
        raw = json.loads((folder / demonstrations.META_FILE).read_text())
        raw["episodes"][0]["file"] = "../../../meta.json"
        raw["episodes"][1]["length"] = 10**9
        (folder / demonstrations.META_FILE).write_text(json.dumps(raw))
        return folder

    base = f"/datasets/{_keep(store, broken)['id']}"
    assert "outside" in client.get(f"{base}/episodes").json()["detail"]
    assert len(client.get(f"{base}/episodes/1").json()["steps"]) == 5, "only the steps that are there"

    def invalid(folder: Path) -> Path:
        _steps(folder)
        (folder / episode_steps.META_FILE).write_text(json.dumps({"format": episode_steps.FORMAT, "version": 1}))
        return folder

    base = f"/datasets/{_keep(store, invalid)['id']}"
    assert client.get(base).json()["item_count"] is None
    assert client.get(f"{base}/statistics").status_code == client.get(f"{base}/episodes").status_code == 404


def test_pickled_or_oversized_arrays_are_refused(tmp_path: Path) -> None:
    file = tmp_path / "a.npz"
    np.savez(
        file, state=np.array([{"a": 1}], dtype=object), wide=np.zeros((1, episode_sets.MAX_ROW_BYTES + 1), np.uint8)
    )
    for name in ("state", "wide"):
        with pytest.raises(ValueError, match=r"plain array|too large"):
            episode_sets.read_rows(file, name, 0, 1)


def _run(stage_id: str, out: Path, settings: dict[str, Any]) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    context = StageContext(out, RunHooks(), "default", "run-1")
    result: dict[str, Any] = stage.run(stage.config.model_validate(settings), context)
    return result


def test_recorded_episodes_are_kept_as_versions_and_learned_from(
    store: DatasetStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episode_sets, "default_dataset_store", lambda: store)
    with registered("modelwright-rl"):
        first = _run("record_episodes", tmp_path / "1", {"episodes": 3, "save_as": "walks"})
        second = _run("record_episodes", tmp_path / "2", {"episodes": 2, "save_as": "walks"})
        assert (first["dataset_version"], second["dataset_version"]) == ("v1", "v2")
        kept = store.get(first["dataset_id"])
        assert kept["kind"] == "episodes"
        assert kept["produced_by"] == {
            "execution_id": "run-1",
            "pipeline_name": "Record episodes",
            "kind": "pipeline_run",
        }
        learned = _run("learn_from_episodes", tmp_path / "3", {"episodes_path": kept["path"], "epochs": 1})
        assert learned["metrics"]["episodes_used"] == 3
        assert "dataset_id" not in _run("record_episodes", tmp_path / "4", {"episodes": 1})


def test_recorded_demonstrations_are_kept_and_learned_from(
    store: DatasetStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episode_sets, "default_dataset_store", lambda: store)
    with registered("modelwright-robotics"):
        made = _run("record_demonstrations", tmp_path / "1", {"episodes": 2, "image_size": 16, "save_as": "pushes"})
        kept = store.get(made["dataset_id"])
        assert kept["kind"] == "demonstrations" and episode_sets.replay(kept, 0)["steps"][0]["has_frame"]
        settings = {"demonstrations_path": kept["path"], "epochs": 1, "observation": "state"}
        assert _run("learn_from_demonstrations", tmp_path / "2", settings)["artifacts"]


def test_an_unknown_episode_is_named(store: DatasetStore) -> None:
    with pytest.raises(DatasetError, match="no episode 7"):
        episode_sets.replay(_keep(store, _steps), 7)
