"""Caption images and the Image-text output: a vision-language model captions image rows and a build writes them as
an image-text dataset (images/ plus manifest.jsonl, D24 §3)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from ml.vlm_fixtures import build_tiny_vlm

from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.ml.runtime import vlm_runtime
from backend.core.features.data_pipelines import DataPipelineBuildConfig, build_dataset, engine, step_catalog
from backend.core.features.data_pipelines.service import _runs_model
from backend.core.features.data_pipelines.steps.caption import PREVIEW_IMAGES

from .test_engine import context, edges, image_folder, node, store, upload_folder  # noqa: F401  (a fixture)


def _document(dataset_id: str, model: str, fmt: str = "image_text", **caption: Any) -> dict[str, Any]:
    return {
        "nodes": [
            node("src", "image_folder", dataset_id=dataset_id),
            node("clean", "remove_bad_files"),
            node("cap", "caption_images", **{"model": model, "max_new_tokens": 8, "batch_size": 2, **caption}),
            node("out", "write_dataset", dataset="pets-captioned", format=fmt),
        ],
        "edges": edges(("src", "clean"), ("clean", "cap"), ("cap", "out")),
    }


def _build(store: DatasetStore, document: dict[str, Any]) -> dict[str, Any]:
    config = DataPipelineBuildConfig(
        pipeline_id="dp_1", pipeline_name="captions", revision=1, project_id="default", document=document
    )
    return build_dataset(
        config, execution_id="ex-1", datasets=store, control=lambda: None, report=lambda p, m, metrics=None: None
    )


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """vlm_runtime without a model: each image's caption names its size; returns the batch sizes asked for."""
    batches: list[int] = []

    class Model:
        def parameters(self) -> Any:
            import torch

            return iter([torch.zeros(1)])

    def caption_images(model: Any, processor: Any, images: list[Any], prompt: str, **kwargs: Any) -> list[str]:
        batches.append(len(images))
        return [f"a {img.width}x{img.height} picture" for img in images]

    monkeypatch.setattr(vlm_runtime, "load", lambda path, device=None: (Model(), object()))
    monkeypatch.setattr(vlm_runtime, "caption_images", caption_images)
    return batches


def test_a_build_captions_every_image_with_a_real_model_and_writes_image_text_pairs(
    store: DatasetStore, tmp_path: Path
) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    model = build_tiny_vlm(tmp_path / "vlm")  # under RUNTIME_PATH, so the step may read it
    result = _build(store, _document(dataset_id, str(model)))
    meta = store.get(result["dataset_id"])
    assert meta["kind"] == "image_text" and result["rows"] == 5  # the broken file and one duplicate removed
    root = Path(meta["path"])
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and all(r["caption"].strip() and (root / r["image"]).is_file() for r in rows)
    assert {r["image"].split("/")[0] for r in rows} == {"images"} and {r["label"] for r in rows} == {"cat", "dog"}


def test_a_preview_captions_only_the_first_images_and_existing_captions_are_kept(
    store: DatasetStore, tmp_path: Path, fake_model: list[int]
) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    document = _document(dataset_id, "HuggingFaceTB/SmolVLM-256M-Instruct", batch_size=3)
    preview = engine.run_graph(document, "cap", context(store, sample_rows=50))
    assert preview.error is None, preview.error
    rows = preview.rows("cap")
    assert sum(1 for r in rows if "caption" in r.fields) == PREVIEW_IMAGES and fake_model == [3, 1]
    assert any("first 4 images" in message for message, _ in preview.runs["cap"].result.warnings)

    fake_model.clear()
    bare = [replace(r, fields={k: v for k, v in r.fields.items() if k != "caption"}) for r in rows]
    labelled = [bare[0].with_fields(caption="already here"), *bare[1:]]
    from backend.core.features.data_pipelines.steps.caption import CaptionSettings, run_caption

    again = run_caption("cap", CaptionSettings(), labelled, context(store))
    assert again.rows[0].fields["caption"] == "already here" and fake_model == [len(rows) - 1]
    assert again.metrics == {"device": "cpu"}
    redo = run_caption("cap", CaptionSettings(keep_existing=False), labelled, context(store))
    assert redo.rows[0].fields["caption"].endswith("picture")


def test_bad_inputs_are_refused_with_the_field_named(
    store: DatasetStore, tmp_path: Path, fake_model: list[int]
) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    outside = engine.run_graph(_document(dataset_id, "/etc/models/vlm"), "cap", context(store, sample_rows=10))
    assert outside.error is not None and outside.error.field == "model"
    uncaptioned = {
        "nodes": [
            node("src", "image_folder", dataset_id=dataset_id),
            node("clean", "remove_bad_files"),
            node("out", "write_dataset", dataset="x", format="image_text"),
        ],
        "edges": edges(("src", "clean"), ("clean", "out")),
    }
    refused = engine.run_graph(uncaptioned, "out", context(store, sample_rows=10))
    assert refused.error is not None and "add a 'Caption images' step" in str(refused.error)
    assert refused.error.field == "format"


def test_the_step_is_listed_for_images_and_its_preview_gets_the_model_time_limit() -> None:
    step = {s["id"]: s for s in step_catalog()}["caption_images"]
    assert step["modalities"] == ["image"] and {f["key"] for f in step["fields"]} >= {"model", "prompt", "column"}
    formats = {s["id"]: s for s in step_catalog()}["write_dataset"]["fields"][1]["options"]
    assert "image_text" in {o["value"] for o in formats}
    assert _runs_model(_document("d", "m/x")) and not _runs_model({"nodes": [node("src", "image_folder")]})
