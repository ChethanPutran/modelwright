"""The records program (C1): several named graph inputs fed from record fields, several outputs, served by name."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.records_program import RecordsError, parse_input_map

from .test_graph_model_stages import _server

COLOURS = {"red": 0, "blue": 2}


def _image(colour: str, rng: np.random.RandomState) -> Image.Image:
    pixels = rng.randint(0, 60, (8, 8, 3)).astype(np.uint8)
    pixels[..., COLOURS[colour]] = 210
    return Image.fromarray(pixels)


def _dataset(root: Path, rows: int = 48) -> Path:
    """Records with an image file, a question and two numbers; the label is the image's colour."""
    rng = np.random.RandomState(0)
    (root / "images").mkdir(parents=True)
    lines = []
    for i in range(rows):
        colour = "red" if i % 2 else "blue"
        _image(colour, rng).save(root / "images" / f"{i}.png")
        record = {
            "photo": f"images/{i}.png",
            "question": rng.choice(["what colour is it", "which colour", "colour?"]),
            "extra": [float(rng.rand()), float(rng.rand())],
            "label": colour,
        }
        lines.append(json.dumps(record))
    (root / "train.jsonl").write_text("\n".join(lines) + "\n")
    return root / "train.jsonl"


def _node(node_id: str, op: str, **params: Any) -> dict[str, Any]:
    return {"id": node_id, "uid": node_id, "op": op, "params": params}


def two_input_package(aux: bool = False) -> dict[str, Any]:
    """image [B, 3, 8, 8] and question tokens [B, T] (T up to 16) -> logits [B, 2]; with ``aux``, also a scalar."""
    nodes = [
        _node("flat", "core.tensor.Flatten@1"),
        _node("img_fc", "core.nn.Linear@1", in_features=192, out_features=16),
        _node("embed", "core.nn.Embedding@1", num_embeddings=259, embedding_dim=16),
        _node("q_mean", "core.tensor.mean@1", dim=1),
        _node("cat", "core.math.concat@1", dim=1),
        _node("act", "core.act.ReLU@1"),
        _node("head", "core.nn.Linear@1", in_features=32, out_features=2),
    ]
    edges = [
        {"src": "$in:image", "dst": "flat:x"},
        {"src": "flat:out", "dst": "img_fc:x"},
        {"src": "$in:question", "dst": "embed:x"},
        {"src": "embed:out", "dst": "q_mean:x"},
        {"src": "img_fc:out", "dst": "cat:a"},
        {"src": "q_mean:out", "dst": "cat:b"},
        {"src": "cat:out", "dst": "act:x"},
        {"src": "act:out", "dst": "head:x"},
        {"src": "head:out", "dst": "$out:logits"},
    ]
    outputs = [{"name": "logits"}]
    if aux:  # a scalar side output: the mean activation, which the objective adds to the loss
        nodes += [_node("side1", "core.tensor.mean@1", dim=1), _node("side2", "core.tensor.mean@1", dim=0)]
        edges += [
            {"src": "act:out", "dst": "side1:x"},
            {"src": "side1:out", "dst": "side2:x"},
            {"src": "side2:out", "dst": "$out:side"},
        ]
        outputs.append({"name": "side"})
    return {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": "image_question",
        "symbols": {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "T": {"kind": "seq", "min": 1, "example": 16, "max": 16},
        },
        "definitions": {
            "Model": {
                "inputs": [
                    {"name": "image", "type": {"dtype": "float32", "shape": ["B", 3, 8, 8]}},
                    {"name": "question", "type": {"dtype": "int64", "shape": ["B", "T"]}},
                ],
                "outputs": outputs,
                "nodes": nodes,
                "edges": edges,
            }
        },
        "submodels": {"model": {"definition": "Model"}},
    }


def _with_objective(package: dict[str, Any]) -> dict[str, Any]:
    """loss = cross-entropy(logits, target) + side; cross-entropy is logged as a metric."""
    package["definitions"]["Objective"] = {
        "inputs": [
            {"name": "logits", "type": {"dtype": "float32", "shape": ["B", 2]}},
            {"name": "side", "type": {"dtype": "float32", "shape": []}},
            {"name": "target", "type": {"dtype": "int64", "shape": ["B"]}},
        ],
        "outputs": [{"name": "loss"}, {"name": "ce"}],
        "nodes": [_node("ce_fn", "core.loss.CrossEntropy@1"), _node("total", "core.math.add@1")],
        "edges": [
            {"src": "$in:logits", "dst": "ce_fn:pred"},
            {"src": "$in:target", "dst": "ce_fn:target"},
            {"src": "ce_fn:out", "dst": "total:a"},
            {"src": "$in:side", "dst": "total:b"},
            {"src": "total:out", "dst": "$out:loss"},
            {"src": "ce_fn:out", "dst": "$out:ce"},
        ],
    }
    package["submodels"]["objective"] = {"definition": "Objective"}
    return package


def _train(tmp_path: Path, package: dict[str, Any], data: Path, **options: Any) -> dict[str, Any]:
    return run_program(
        ProgramParams(
            program="records",
            package=package,
            dataset_path=str(data),
            output_dir=str(tmp_path / "model"),
            learning_rate=1e-2,
            batch_size=8,
            num_epochs=6,
            device="cpu",
            validation_split=0.25,
            options={"input_map": "image:photo", **options},
        )
    )


def test_two_named_inputs_train_from_their_fields(tmp_path: Path) -> None:
    result = _train(tmp_path, two_input_package(), _dataset(tmp_path / "data"))
    assert result["metrics"]["val_accuracy"] >= 0.9, result["metrics"]
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    spec = json.loads((tmp_path / "model" / "spec.json").read_text())
    assert spec["kind"] == "records" and spec["classes"] == ["blue", "red"]
    assert [(i["name"], i["field"], i["encoding"], i["shape"]) for i in spec["inputs"]] == [
        ("image", "photo", "image", [3, 8, 8]),
        ("question", "question", "text", [16]),
    ]
    # The runtime encodes records as training did and predicts by field name.
    gm = graph_runtime.load(tmp_path / "model")
    rng = np.random.RandomState(5)
    images = {"r": _image("red", rng), "b": _image("blue", rng)}
    preds = gm.predict_records(
        [{"photo": "r", "question": "which colour"}, {"photo": "b", "question": "colour?"}],
        open_image=images.__getitem__,
    )
    assert [p["label"] for p in preds] == ["red", "blue"]


def test_every_output_reaches_the_objective_graph(tmp_path: Path) -> None:
    result = _train(tmp_path, _with_objective(two_input_package(aux=True)), _dataset(tmp_path / "data"))
    assert "val_ce" in result["metrics"] and result["metrics"]["val_accuracy"] >= 0.9
    assert (tmp_path / "model" / "objective.py").is_file()


def test_numbers_and_lists_feed_an_input_of_the_same_name(tmp_path: Path) -> None:
    rng = np.random.RandomState(1)
    rows = [{"extra": [float(a), float(b)], "y": float(2 * a - b)} for a, b in rng.rand(64, 2)]
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    package = {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": "lin",
        "symbols": {"B": {"kind": "batch", "min": 1, "example": 8}},
        "definitions": {
            "Model": {
                "inputs": [{"name": "extra", "type": {"dtype": "float32", "shape": ["B", 2]}}],
                "outputs": [{"name": "y"}],
                "nodes": [_node("fc", "core.nn.Linear@1", in_features=2, out_features=1)],
                "edges": [{"src": "$in:extra", "dst": "fc:x"}, {"src": "fc:out", "dst": "$out:y"}],
            }
        },
        "submodels": {"model": {"definition": "Model"}},
    }
    result = _train(tmp_path, package, tmp_path / "d.jsonl", input_map="", target_field="y")
    assert result["task"] == "regression" and "val_rmse" in result["metrics"]
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]


def test_records_and_graph_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    data = _dataset(tmp_path / "data", rows=8)
    with pytest.raises(RecordsError, match=r"reads field 'image'.*input_map=image:<field>"):
        _train(tmp_path, two_input_package(), data, input_map="")
    with pytest.raises(RecordsError, match="does not have"):
        _train(tmp_path, two_input_package(), data, input_map="image:photo|caption:question")
    with pytest.raises(RecordsError, match="must be a scalar loss"):
        package = two_input_package(aux=True)
        package["definitions"]["Model"]["edges"][-1] = {"src": "side1:out", "dst": "$out:side"}  # [B], not a scalar
        _train(tmp_path, package, data)
    with pytest.raises(RecordsError, match="no target field 'answer'"):
        _train(tmp_path, two_input_package(), data, target_field="answer")
    assert parse_input_map("a:x | b:y") == {"a": "x", "b": "y"}
    with pytest.raises(RecordsError, match="input:field"):
        parse_input_map("a=x")


def test_the_server_predicts_records_with_base64_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.engines.ml.serving.deploy import build_context, usage

    _train(tmp_path, two_input_package(), _dataset(tmp_path / "data"))
    model = str(tmp_path / "model")
    assert '"records"' in usage("http://localhost:9000", model)["predict"]
    client = _server(build_context(model, tmp_path / "ctx"), monkeypatch)
    info = client.get("/info").json()
    assert info["input"] == "records" and [f["field"] for f in info["fields"]] == ["photo", "question"]
    buffer = io.BytesIO()
    _image("red", np.random.RandomState(9)).save(buffer, format="PNG")
    record = {"photo": base64.b64encode(buffer.getvalue()).decode(), "question": "which colour"}
    response = client.post("/predict", json={"records": [record]})
    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["label"] == "red"
    missing = client.post("/predict", json={"records": [{"photo": record["photo"]}]})
    assert missing.status_code == 400 and "question" in missing.text


def test_evaluation_and_optimization_handle_records_models(tmp_path: Path) -> None:
    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
    from backend.core.engines.ml.optimization.graph_model import optimize_graph_model

    data = _dataset(tmp_path / "data")
    _train(tmp_path, two_input_package(), data)
    result = evaluate_graph_model(str(tmp_path / "model"), str(data))
    assert result["split"] == "validation" and result["metrics"]["evaluated_samples"] == 12
    assert result["metrics"]["accuracy"] >= 0.9 and result["samples"][0]["target"] in ("red", "blue")
    quantized = optimize_graph_model(str(tmp_path / "model"), tmp_path / "q", "quantization")["model_path"]
    assert evaluate_graph_model(quantized, str(data))["metrics"]["accuracy"] >= 0.9
    from first_party_plugins import registered

    from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS, run_method

    pytest.importorskip("onnxruntime")
    with registered("modelwright-onnx"), pytest.raises(ValueError, match="ONNX export takes one float input"):
        run_method(OPTIMIZATIONS.get("onnx"), str(tmp_path / "model"), tmp_path / "o", 0.5, None, lambda p, m: None)
