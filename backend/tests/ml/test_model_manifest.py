"""D31 §3: one reader tells the saved formats apart, from the files each trainer and optimizer writes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.core.engines.ml.runtime import serving_app
from backend.core.engines.ml.runtime.manifest import Manifest, describe, record

VLM_SUMMARY = {"task": "image_captioning"}
MASKED = {"architectures": ["BertForMaskedLM"]}
VLM = {"config.json": {}, "processor_config.json": {}, "training_summary.json": VLM_SUMMARY}


def _write(folder: Path, files: dict[str, object]) -> None:
    for name, content in files.items():
        target = folder / name
        target.parent.mkdir(exist_ok=True)
        target.write_text("" if content is None else json.dumps(content), encoding="utf-8")


@pytest.mark.parametrize(
    ("files", "kind", "model", "variant", "soft_prompt"),
    [
        ({"spec.json": {}, "model.py": None}, "graph", "graph_module", "", False),
        ({"spec.json": {}, "model.py": None, "optimization.json": {"format": "onnx"}}, "graph", "graph_module", "onnx",
         False),
        ({"spec.json": {"format": "mgir-sklearn"}, "model.py": None}, "estimator", "sklearn_estimator", "", False),
        (VLM, "vision_language", "hf_vision_language", "", False),
        ({"config.json": {"vision_config": {}}, "preprocessor_config.json": {}}, "vision_language",
         "hf_vision_language", "", False),
        ({"config.json": {}, "model.safetensors": None}, "language", "hf_causal_lm", "", False),
        ({"config.json": MASKED}, "language", "hf_masked_lm", "", False),
        ({"config.json": {}, "optimization.json": {"format": "quantized_state_dict"}}, "language", "hf_causal_lm",
         "quantized_state_dict", False),
        ({"prompt.json": {}, "base/config.json": {}}, "language", "hf_causal_lm", "", True),
    ],
)  # fmt: skip
def test_what_is_recorded_is_what_the_files_say(
    tmp_path: Path, files: dict[str, object], kind: str, model: str, variant: str, soft_prompt: bool
) -> None:
    _write(tmp_path, files)
    older = describe(tmp_path)  # a folder saved before manifests were recorded
    assert (older.kind, older.model, older.variant, older.soft_prompt) == (kind, model, variant, soft_prompt)
    record(tmp_path)
    assert json.loads((tmp_path / "pipeline.json").read_text())["kind"] == kind
    assert describe(tmp_path) == older


def test_an_assembled_model_keeps_its_own_file(tmp_path: Path) -> None:
    own = {"preprocess": [{"name": "text_tokens"}], "model": {"name": "text_classifier", "options": {"width": 8}}}
    _write(tmp_path, {"pipeline.json": own, "model.safetensors": None, "config.json": {}})
    record(tmp_path)
    assert json.loads((tmp_path / "pipeline.json").read_text()) == own
    assert describe(tmp_path) == Manifest("assembled", ("text_tokens",), "text_classifier")


def test_a_recorded_manifest_is_replaced_when_the_folder_is_saved_again(tmp_path: Path) -> None:
    _write(tmp_path, {"config.json": {}})
    record(tmp_path)
    _write(tmp_path, {"optimization.json": {"format": "half_precision"}})
    record(tmp_path)
    assert describe(tmp_path).variant == "half_precision"


def test_a_layout_the_reader_does_not_know_is_not_recorded(tmp_path: Path) -> None:
    _write(tmp_path, {"spec.json": {}, "generator.safetensors": None})  # a plugin's own kind of model
    record(tmp_path)
    assert not (tmp_path / "pipeline.json").exists()
    assert describe(tmp_path).kind == "language"  # as before: asked to load it, it fails there


def test_a_server_names_the_components_of_its_model(tmp_path: Path) -> None:
    app = serving_app.create_app("t", SimpleNamespace(install=lambda app: None), lambda: {"task": "x"})
    serving_app.name_components(app, tmp_path)  # a plugin's layout records none
    client = TestClient(app)
    assert client.get("/info").json() == {"task": "x"}
    _write(tmp_path, {"config.json": {}})
    record(tmp_path)
    serving_app.name_components(app, tmp_path)
    assert client.get("/info").json()["components"] == {
        "preprocess": ["hf_tokenizer"],
        "model": "hf_causal_lm",
        "decode": "generate",
    }
