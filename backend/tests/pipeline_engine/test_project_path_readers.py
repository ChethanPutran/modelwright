"""ISS-0416: readers of literal paths outside the pipeline steps refuse another project's outputs, and deployments
keep their build contexts and token files in a folder of their project."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines.context import make_context
from backend.core.features.data_pipelines.rows import StepError
from backend.core.features.deployment.deployer import deployment_root, legacy_deployment_root
from backend.core.features.deployment.deployments import ROUTING_TOKEN_SUFFIX, new_secret_file, secret_file
from backend.core.features.evaluation.reports import ReportNotFoundError, _thumbnail
from backend.core.features.labeling.models import LabelingError
from backend.core.features.labeling.suggestions import load_model
from backend.core.platform.config import settings
from backend.core.tenancy.projects import path_project, project_output_path

MINE, THEIRS = "p_0000000000aa", "p_0000000000bb"
THUMBNAIL_SIDE = 16


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "var"
    monkeypatch.setattr(settings, "RUNTIME_PATH", root)
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", root / "data")
    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", root / "models")
    monkeypatch.setattr(settings, "INPUT_PATH_CHECK", True)
    return root


def _output(kind: str, project: str, name: str = "j1") -> Path:
    folder = project_output_path(settings.DATA_STORAGE_PATH, kind, project, name)
    folder.mkdir(parents=True)
    return folder


def test_a_data_pipeline_source_cannot_read_another_projects_outputs(runtime: Path) -> None:
    theirs, mine = _output("processed", THEIRS), _output("processed", MINE)
    context = make_context(MINE, DatasetStore(runtime / "data" / "uploads", 2**20), lambda: None, None)
    with pytest.raises(StepError, match="another project"):
        context.check_path(str(theirs))
    assert context.check_path(str(mine)) == mine.resolve()
    older = runtime / "data" / "processed" / "j0"  # written before project folders: not refused by this check
    older.mkdir(parents=True)
    assert context.check_path(str(older)) == older.resolve()


def test_an_evaluation_thumbnail_reads_only_its_projects_dataset_folder(runtime: Path) -> None:
    for project in (MINE, THEIRS):
        folder = _output("featurized", project)
        Image.new("RGB", (32, 32)).save(folder / "a.png")
    with pytest.raises(ReportNotFoundError, match="another project"):
        _thumbnail(
            MINE,
            str(project_output_path(settings.DATA_STORAGE_PATH, "featurized", THEIRS, "j1")),
            "a.png",
            THUMBNAIL_SIDE,
        )
    jpeg = _thumbnail(
        MINE, str(project_output_path(settings.DATA_STORAGE_PATH, "featurized", MINE, "j1")), "a.png", THUMBNAIL_SIDE
    )
    assert Image.open(io.BytesIO(jpeg)).size == (THUMBNAIL_SIDE, THUMBNAIL_SIDE)


def test_a_labeling_suggestion_model_of_another_project_is_refused(runtime: Path) -> None:
    theirs = project_output_path(settings.MODEL_STORAGE_PATH, "training", THEIRS, "j1")
    theirs.mkdir(parents=True)
    with pytest.raises(LabelingError, match="another project"):
        load_model(str(theirs), {"project_id": MINE})
    # The task's own project passes the check and fails later, on what the folder holds.
    with pytest.raises(LabelingError, match="not a trained Model Studio model"):
        load_model(str(theirs), {"project_id": THEIRS})


def test_deployments_keep_their_files_in_their_projects_folder(runtime: Path) -> None:
    root = deployment_root(MINE)
    assert root == (runtime / "data" / "deployments" / MINE).resolve() and path_project(root) == MINE
    assert deployment_root(None) == (runtime / "data" / "deployments" / "default").resolve()
    token, _ = new_secret_file(root, "d1", ROUTING_TOKEN_SUFFIX)
    assert secret_file({"job_id": "d1", "project_id": MINE}, ROUTING_TOKEN_SUFFIX) == token
    assert secret_file({"job_id": "d1", "project_id": THEIRS}, ROUTING_TOKEN_SUFFIX) is None
    # A deployment made before project folders keeps its token in the flat folder, where it is still found.
    older, _ = new_secret_file(legacy_deployment_root(), "d0", ROUTING_TOKEN_SUFFIX)
    assert secret_file({"job_id": "d0", "project_id": MINE}, ROUTING_TOKEN_SUFFIX) == older


def test_a_deployment_folder_is_only_ever_a_folder_of_the_deployments_folder(runtime: Path) -> None:
    for bad in ("../keys", "..", "default/../../x", "a/b", ".hidden"):
        with pytest.raises(ValueError, match="not a project id"):
            deployment_root(bad)
    assert deployment_root("vision-experiments") == (runtime / "data" / "deployments" / "vision-experiments").resolve()
