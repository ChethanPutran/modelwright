"""Which built-in evaluation takes a saved model folder, and what can be judged (D29 §6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.core.engines.ml.evaluation.formats import FORMATS, format_of
from backend.core.engines.ml.runtime import graph_runtime, pipeline_runtime


def _folder(tmp_path: Path, files: dict[str, object]) -> str:
    for name, content in files.items():
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
    return str(tmp_path)


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({pipeline_runtime.PIPELINE_FILE: {}, "model.safetensors": {}}, "components"),
        ({graph_runtime.SPEC_FILE: {}, graph_runtime.MODEL_FILE: {}}, "graph"),
        ({"config.json": {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]}}, "language"),
        ({}, "language"),
    ],
)
def test_the_format_of_a_saved_model(tmp_path: Path, files: dict[str, object], expected: str) -> None:
    assert format_of(_folder(tmp_path, files)).id == expected


def test_only_a_language_model_can_be_judged() -> None:
    assert [f.id for f in FORMATS if f.judged] == ["language"]
