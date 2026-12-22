"""core/features/data_pipelines: the steps, the graph rules, a sampled run and a build written into a dataset store."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import (
    DataPipelineBuildConfig,
    DocumentError,
    RunStopped,
    build_dataset,
    engine,
    graph,
    step_catalog,
)
from backend.core.features.data_pipelines.context import control_checkpoint, make_context
from backend.core.features.data_pipelines.rows import RunContext, StepError
from backend.core.platform.config import settings


def _image(path: Path, colour: tuple[int, int, int], size: tuple[int, int] = (40, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)


def image_folder(root: Path) -> Path:
    """cat: 4 images (two byte-identical), dog: 2 images and a broken file."""
    _image(root / "cat" / "a.png", (255, 0, 0))
    _image(root / "cat" / "b.png", (255, 0, 0))
    _image(root / "cat" / "c.png", (0, 255, 0), (50, 20))
    _image(root / "cat" / "d.png", (0, 0, 255))
    _image(root / "dog" / "e.png", (9, 9, 9))
    _image(root / "dog" / "f.png", (90, 90, 90))
    (root / "dog" / "broken.png").write_bytes(b"not a png")
    return root


def node(node_id: str, step: str, **settings_: Any) -> dict[str, Any]:
    return {"id": node_id, "step": step, "title": node_id, "settings": settings_, "position": {"x": 0, "y": 0}}


def edges(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"source": s, "target": t} for s, t in pairs]


def image_document(dataset_id: str, dataset_name: str = "pets-clean") -> dict[str, Any]:
    return {
        "nodes": [
            node("src", "image_folder", dataset_id=dataset_id),
            node("clean", "remove_bad_files"),
            node("resize", "resize_normalise", size=16),
            node("split", "split", train=0.5, validation=0.25, test=0.25),
            node("aug", "augment", copies=1),
            node("out", "write_dataset", dataset=dataset_name),
        ],
        "edges": edges(
            ("src", "clean"),
            ("clean", "resize"),
            ("resize", "split"),
            ("split", "aug"),
            ("split", "out"),
            ("aug", "out"),
        ),
    }


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatasetStore:
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path))
    return DatasetStore(tmp_path / "uploads", 2**22)


def upload_folder(store: DatasetStore, folder: Path, project: str = "default") -> str:
    """Upload ``folder`` as a zip, as the Datasets page does."""
    archive = shutil.make_archive(str(folder.parent / folder.name), "zip", folder.parent, folder.name)
    writer = store.writer(Path(archive).name, project)
    writer.write(Path(archive).read_bytes())
    return str(writer.finish()["id"])


def context(store: DatasetStore, project: str = "default", sample_rows: int | None = None) -> RunContext:
    return make_context(project, store, lambda: None, sample_rows)


def test_the_catalog_lists_every_category_and_disables_steps_not_built() -> None:
    catalog = {step["id"]: step for step in step_catalog()}
    assert {s["category"] for s in catalog.values()} == {"source", "transform", "split", "output"}
    assert catalog["hub_dataset"]["disabled"] is True
    assert not any(catalog[s]["disabled"] for s in ("image_folder", "resize_normalise", "filter_rows", "split"))
    size = next(f for f in catalog["resize_normalise"]["fields"] if f["key"] == "size")
    assert (size["default"], size["min"], size["max"]) == (224, 16, 1024)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"nodes": [node("a", "nope")], "edges": []}, "unknown step"),
        ({"nodes": [node("a", "split"), node("a", "split")], "edges": []}, "unique"),
        ({"nodes": [node("a", "split"), node("b", "split")], "edges": edges(("a", "b"), ("b", "a"))}, "cycle"),
        ({"nodes": [node("a", "write_dataset"), node("b", "write_dataset")], "edges": []}, "one dataset"),
        ({"nodes": [node("a", "hub_dataset")], "edges": []}, "cannot be used yet"),
        ({"nodes": [node("a", "split", train=2)], "edges": []}, "train"),
        ({"nodes": [node("a", "split"), node("s", "table_file")], "edges": edges(("a", "s"))}, "takes no input"),
    ],
)
def test_bad_documents_are_refused_with_the_step_named(document: dict[str, Any], message: str) -> None:
    with pytest.raises(DocumentError, match=message):
        graph.check_document(document)


def test_a_build_needs_an_output_step() -> None:
    with pytest.raises(DocumentError, match="Write dataset"):
        graph.check_runnable({"nodes": [node("a", "split")], "edges": []})


def test_a_build_needs_the_output_step_to_name_its_dataset() -> None:
    document = {"nodes": [node("src", "table_file"), node("out", "write_dataset")], "edges": edges(("src", "out"))}
    with pytest.raises(DocumentError, match="Name the dataset"):
        graph.check_runnable(document)
    document["nodes"][1]["settings"] = {"dataset": "clean"}
    assert graph.check_runnable(document) == "out"


def test_image_steps_remove_bad_files_split_and_augment_reproducibly(store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    document = image_document(dataset_id)
    first = engine.run_graph(document, "aug", context(store))
    assert first.error is None
    assert len(first.rows("src")) == 7
    assert len(first.rows("clean")) == 5  # one corrupt, one duplicate
    splits = [row.fields["split"] for row in first.rows("split")]
    assert splits.count("train") >= 2 and set(splits) <= {"train", "validation", "test"}
    augmented = [row for row in first.rows("aug") if row.variant == "augmented"]
    assert len(augmented) == splits.count("train")
    second = engine.run_graph(document, "aug", context(store))
    assert [r.image for r in second.rows("aug")] == [r.image for r in first.rows("aug")]
    assert "aug" not in engine.run_graph(document, "split", context(store)).runs


def test_table_steps_filter_select_and_dedupe(store: DatasetStore, tmp_path: Path) -> None:
    table = tmp_path / "rows.csv"
    with table.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "score", "city"])
        writer.writerows([[1, 5, "Oslo"], [2, 9, "Rome"], [2, 9, "Rome"], [3, 12, "Oslo"]])
    document = {
        "nodes": [
            node("src", "table_file", path=str(table)),
            node("dedupe", "dedupe_rows"),
            node("filter", "filter_rows", column="score", operator="greater", value="6"),
            node("select", "select_columns", columns="id, city"),
        ],
        "edges": edges(("src", "dedupe"), ("dedupe", "filter"), ("filter", "select")),
    }
    run = engine.run_graph(document, "select", context(store))
    assert run.error is None
    assert [row.fields for row in run.rows("select")] == [{"id": 2, "city": "Rome"}, {"id": 3, "city": "Oslo"}]
    sample = engine.run_graph(document, "src", context(store, sample_rows=2))
    assert engine.sampled_rows(sample) == 2


def test_a_step_error_names_its_step_and_field(store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    document = {
        "nodes": [node("src", "image_folder", dataset_id=dataset_id), node("f", "filter_rows", column="nope")],
        "edges": edges(("src", "f")),
    }
    run = engine.run_graph(document, "f", context(store))
    assert isinstance(run.error, StepError)
    assert (run.error.node_id, run.error.field) == ("f", "column")


def test_a_source_cannot_read_another_projects_dataset_or_a_path_outside_the_allowed_folders(
    store: DatasetStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"), project="other")
    run = engine.run_graph(
        {"nodes": [node("src", "image_folder", dataset_id=dataset_id)], "edges": []}, "src", context(store)
    )
    assert run.error is not None and "No dataset" in str(run.error)
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path / "runtime"))
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", "")
    outside = engine.run_graph(
        {"nodes": [node("src", "image_folder", path=str(tmp_path / "pets"))], "edges": []}, "src", context(store)
    )
    assert outside.error is not None and "outside the folders" in str(outside.error)


def test_a_build_writes_a_new_dataset_version_with_its_provenance(store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    config = DataPipelineBuildConfig(
        pipeline_id="dp_1", pipeline_name="prep", revision=3, project_id="default", document=image_document(dataset_id)
    )
    progress: list[float] = []
    result = build_dataset(
        config,
        execution_id="ex-1",
        datasets=store,
        control=lambda: None,
        report=lambda p, m, metrics=None: progress.append(p),
    )
    assert result["dataset_name"] == "pets-clean" and result["dataset_version"] == "v1"
    assert progress == sorted(progress) and progress[-1] <= 99
    meta = store.get(result["dataset_id"])
    assert meta["kind"] == "image_folder"
    assert meta["produced_by"] == {
        "execution_id": "ex-1",
        "pipeline_id": "dp_1",
        "pipeline_name": "prep",
        "revision": "3",
        "kind": "data_pipeline",
        "synthetic_rows": 0,
    }
    root = Path(meta["path"])
    images = sorted(p for p in root.rglob("*.png"))
    assert len(images) == result["rows"] and all(Image.open(p).size == (16, 16) for p in images)
    assert {p.parent.name for p in images} == {"cat", "dog"}
    manifest = json.loads((root / "dataset.json").read_text())
    assert manifest["normalisation"]["name"] == "imagenet" and sum(manifest["splits"].values()) == result["rows"]
    again = build_dataset(
        config, execution_id="ex-2", datasets=store, control=lambda: None, report=lambda p, m, metrics=None: None
    )
    assert again["dataset_version"] == "v2"


def test_online_augment_writes_no_copies_and_records_the_loader_transform(store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    document = image_document(dataset_id)
    aug = next(n for n in document["nodes"] if n["id"] == "aug")
    aug["settings"] = {"online": True, "hflip_p": 0.5, "rotation_degrees": 10, "colour_jitter": "brightness 0.3"}
    planned = engine.run_graph(document, "aug", context(store))
    assert planned.error is None and len(planned.rows("aug")) == len(planned.rows("split"))
    config = DataPipelineBuildConfig(
        pipeline_id="dp_1", pipeline_name="prep", revision=1, project_id="default", document=document
    )
    result = build_dataset(
        config, execution_id=None, datasets=store, control=lambda: None, report=lambda p, m, metrics=None: None
    )
    root = Path(store.get(result["dataset_id"])["path"])
    assert not any("~aug" in p.name for p in root.rglob("*.png"))
    manifest = json.loads((root / "dataset.json").read_text())
    assert manifest["online_augment"] == {"hflip_p": 0.5, "rotation_degrees": 10, "jitter": {"brightness": 0.3}}
    assert manifest["normalisation"]["name"] == "imagenet"


def test_a_stopped_build_leaves_no_dataset(store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    config = DataPipelineBuildConfig(
        pipeline_id="dp_1", pipeline_name="prep", revision=1, project_id="default", document=image_document(dataset_id)
    )
    before = {m["id"] for m in store.list()}
    with pytest.raises(RunStopped):
        build_dataset(
            config, execution_id=None, datasets=store, control=lambda: "stopped", report=lambda p, m, metrics=None: None
        )
    assert {m["id"] for m in store.list()} == before
    assert len(list(store.root.iterdir())) == len(before)


def test_the_build_checkpoint_waits_while_paused(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.data_pipelines import context as context_module

    states = iter(["paused", "paused", None])
    monkeypatch.setattr(context_module, "PAUSE_POLL_SECONDS", 0)
    control_checkpoint(lambda: next(states))()  # returns once resumed


def test_a_table_build_writes_csv(store: DatasetStore, tmp_path: Path) -> None:
    table = tmp_path / "rows.jsonl"
    table.write_text("\n".join(json.dumps({"x": i, "label": "a" if i % 2 else "b"}) for i in range(10)))
    config = DataPipelineBuildConfig(
        pipeline_id="dp_2",
        pipeline_name="t",
        revision=1,
        project_id="default",
        document={
            "nodes": [
                node("src", "table_file", path=str(table)),
                node("split", "split"),
                node("out", "write_dataset", dataset="rows-split", format="csv"),
            ],
            "edges": edges(("src", "split"), ("split", "out")),
        },
    )
    result = build_dataset(
        config, execution_id=None, datasets=store, control=lambda: None, report=lambda p, m, metrics=None: None
    )
    path = Path(store.get(result["dataset_id"])["path"])
    assert path.name == "data.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 and set(rows[0]) == {"x", "label", "split"}


def test_yaml_lists_steps_in_run_order_with_inputs() -> None:
    document = image_document("abc")
    text = graph.yaml_text("prep", document)
    assert text.index("id: src") < text.index("id: clean") < text.index("id: out")
    assert "inputs:\n  - split\n  - aug" in text


def test_synthesize_makes_seeded_noisy_copies_of_train_rows_only(store: DatasetStore, tmp_path: Path) -> None:
    table = tmp_path / "rows.csv"
    with table.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["score", "city", "note"])
        writer.writerows([[10 + i * 3, "Oslo" if i % 2 else "Rome", f"the quick brown fox number {i} jumps"] for i in range(30)])

    def document(**settings_: Any) -> dict[str, Any]:
        return {
            "nodes": [
                node("src", "table_file", path=str(table)),
                node("split", "split", train=0.7, validation=0.15, test=0.15),
                node("syn", "synthesize", **settings_),
            ],
            "edges": edges(("src", "split"), ("split", "syn")),
        }

    first = engine.run_graph(document(copies=2, noise=0.2, seed=5), "syn", context(store))
    assert first.error is None, first.error
    rows = first.rows("syn")
    made = [r for r in rows if r.variant == "synthetic"]
    train = [r for r in first.rows("split") if r.fields["split"] == "train"]
    assert len(made) == 2 * len(train) and all(r.fields["split"] == "train" and r.fields["synthetic"] == 1 for r in made)
    assert all(isinstance(r.fields["score"], int) for r in made) and any(r.fields["score"] != 10 for r in made)
    again = engine.run_graph(document(copies=2, noise=0.2, seed=5), "syn", context(store))
    assert [r.fields for r in again.rows("syn")] == [r.fields for r in rows]
    other = engine.run_graph(document(copies=2, noise=0.2, seed=6), "syn", context(store))
    assert [r.fields for r in other.rows("syn")] != [r.fields for r in rows]

    text = engine.run_graph(document(method="text_edit", column="note", word_dropout=0.3, apply_to="all"), "syn", context(store))
    edited = [r for r in text.rows("syn") if r.variant == "synthetic"]
    assert len(edited) == 30 and all(r.fields["note"].split() for r in edited)
    missing = engine.run_graph(document(method="text_edit"), "syn", context(store))
    assert isinstance(missing.error, StepError) and missing.error.field == "column"
    no_images = engine.run_graph(document(method="image_augment"), "syn", context(store))
    assert isinstance(no_images.error, StepError) and no_images.error.field == "method"


def test_synthesize_augments_images_and_is_listed_in_the_catalog(store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    doc = {
        "nodes": [node("src", "image_folder", dataset_id=dataset_id), node("syn", "synthesize", method="image_augment", apply_to="all")],
        "edges": edges(("src", "syn")),
    }
    run = engine.run_graph(doc, "syn", context(store))
    assert run.error is None and len([r for r in run.rows("syn") if r.variant == "synthetic"]) == 7
    assert any(s["id"] == "synthesize" and not s["disabled"] for s in step_catalog())
