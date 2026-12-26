"""Text classification on token ids (B5): a text column read through a tokenizer (or bytes) into int64 [B, T]."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.ml.modalities.text.classification import encode_texts
from backend.core.engines.ml.modalities.text.codec import ByteCodec
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingError, GraphTrainingParams, train_graph

GOOD = ["good film", "great story", "lovely acting", "a good and great time", "really lovely"]
BAD = ["bad film", "awful story", "poor acting", "a bad and awful time", "really poor"]


def _table(tmp_path: Path, suffix: str = ".csv", column: str = "text") -> Path:
    rows = [(t, "pos") for t in GOOD for _ in range(6)] + [(t, "neg") for t in BAD for _ in range(6)]
    path = tmp_path / f"reviews{suffix}"
    if suffix == ".csv":
        path.write_text(f"{column},label\n" + "".join(f"{t},{y}\n" for t, y in rows))
    else:
        path.write_text("".join(json.dumps({column: t, "label": y}) + "\n" for t, y in rows))
    return path


def _template(length: int = 32) -> dict[str, Any]:
    template = get_template("transformer_text_classifier")
    assert template is not None
    package = copy.deepcopy(template["package"])
    package["symbols"]["T"] = {"kind": "seq", "min": 1, "example": length, "max": length}
    for node in package["definitions"][next(iter(package["definitions"]))]["nodes"]:
        if node["id"].startswith("block"):
            node["params"]["dropout"] = 0.0
    return package


def _params(tmp_path: Path, package: dict[str, Any], data: Path, **kw: Any) -> GraphTrainingParams:
    base: dict[str, Any] = {
        "package": package,
        "dataset_path": str(data),
        "output_dir": str(tmp_path / "out"),
        "num_epochs": 8,
        "batch_size": 16,
        "learning_rate": 1e-3,
        "early_stopping_patience": 0,
        "device": "cpu",
    }
    return GraphTrainingParams(**{**base, **kw})


def test_the_text_classifier_template_trains_on_a_text_column(tmp_path: Path) -> None:
    result = train_graph(_params(tmp_path, _template(), _table(tmp_path)))
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert result["metrics"]["val_accuracy"] >= 0.8
    out = Path(result["model_path"])
    spec = json.loads((out / "spec.json").read_text())
    assert spec["kind"] == "text"
    assert spec["features"] == ["text"]
    assert spec["text"] == {"length": 32, "pad_id": ByteCodec().pad_id, "tokenizer": "bytes"}
    gm = graph_runtime.load(out)
    predictions = gm.predict_texts(["a great and lovely film", "an awful and poor film"])
    assert [p["label"] for p in predictions] == ["pos", "neg"]
    assert tuple(gm.example_input(2).shape) == (2, 32)


def test_a_jsonl_content_column_is_found(tmp_path: Path) -> None:
    result = train_graph(_params(tmp_path, _template(), _table(tmp_path, ".jsonl", "content"), num_epochs=1))
    assert json.loads((Path(result["model_path"]) / "spec.json").read_text())["features"] == ["content"]


def test_texts_are_truncated_and_padded() -> None:
    codec = ByteCodec()
    ids = encode_texts(codec, ["abcdef", "ab"], 4)
    assert ids.tolist() == [[97, 98, 99, 100], [97, 98, codec.pad_id, codec.pad_id]]


def test_an_embedding_smaller_than_the_vocabulary_is_refused(tmp_path: Path) -> None:
    package = _template()
    nodes = package["definitions"][next(iter(package["definitions"]))]["nodes"]
    nodes[0]["params"]["num_embeddings"] = 100
    with pytest.raises(GraphTrainingError, match="has 100 embeddings but the tokenizer has 259"):
        train_graph(_params(tmp_path, package, _table(tmp_path)))


def test_integer_inputs_of_other_ranks_are_still_refused(tmp_path: Path) -> None:
    package = _template()
    definition = package["definitions"][next(iter(package["definitions"]))]
    definition["inputs"][0]["type"]["shape"] = ["B", "T", 2]
    with pytest.raises(GraphTrainingError):
        train_graph(_params(tmp_path, package, _table(tmp_path)))
