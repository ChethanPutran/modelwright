"""D31 §3: one reader tells the saved formats apart, from the files each trainer and optimizer writes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.core.engines.ml.runtime.manifest import Manifest, describe

VLM_SUMMARY = {"task": "image_captioning"}


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"pipeline.json": {}, "model.safetensors": None}, Manifest("assembled")),
        ({"spec.json": {}, "model.py": None}, Manifest("graph")),
        (
            {"spec.json": {}, "model.py": None, "optimization.json": {"format": "onnx"}},
            Manifest("graph", "onnx"),
        ),
        ({"spec.json": {"format": "mgir-sklearn"}, "model.py": None}, Manifest("estimator")),
        (
            {"config.json": {}, "processor_config.json": {}, "training_summary.json": VLM_SUMMARY},
            Manifest("vision_language"),
        ),
        ({"config.json": {"vision_config": {}}, "preprocessor_config.json": {}}, Manifest("vision_language")),
        ({"config.json": {}, "model.safetensors": None}, Manifest("language")),
        (
            {"config.json": {}, "optimization.json": {"format": "quantized_state_dict"}},
            Manifest("language", "quantized_state_dict"),
        ),
        ({"prompt.json": {}, "base/config.json": {}}, Manifest("language", soft_prompt=True)),
        ({}, Manifest("language")),
    ],
)
def test_a_folder_is_described_from_its_files(tmp_path: Path, files: dict[str, object], expected: Manifest) -> None:
    for name, content in files.items():
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        target.write_text("" if content is None else json.dumps(content), encoding="utf-8")
    assert describe(tmp_path) == expected
