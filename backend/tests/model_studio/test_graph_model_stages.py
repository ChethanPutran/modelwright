"""Evaluation, optimization and serving of models trained from Model Studio graphs (ISS-0037). CPU, no Docker."""

from __future__ import annotations

import base64
import copy
import importlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import load_file

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
from backend.core.engines.ml.optimization.graph_model import optimize_graph_model
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingError, GraphTrainingParams, train_graph

ROWS = 300
FEATURES = 16


def _package(template_id: str, out_features: int) -> dict[str, Any]:
    template = get_template(template_id)
    assert template is not None
    package = copy.deepcopy(template["package"])
    head = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")
    head["params"]["out_features"] = out_features
    return package


def _classification_frame(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, FEATURES)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(FEATURES)])
    frame["label"] = np.where(x[:, 0] + x[:, 1] > 0, "yes", "no")
    return frame


def _regression_frame(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, FEATURES)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(FEATURES)])
    frame["price"] = x[:, 0] * 3.0 - x[:, 1] * 2.0 + rng.normal(scale=0.05, size=rows)
    return frame


@pytest.fixture(scope="module")
def classifier(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("clf")
    data = root / "train.csv"
    _classification_frame(ROWS, 1).to_csv(data, index=False)
    train_graph(
        GraphTrainingParams(
            package=_package("mlp_regressor", 2),
            dataset_path=str(data),
            output_dir=str(root / "model"),
            learning_rate=3e-3,
            num_epochs=10,
        )
    )
    return root / "model", data


@pytest.fixture(scope="module")
def image_model(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("img")
    rng = np.random.default_rng(2)
    for name, channel in (("red", 0), ("blue", 2)):
        (root / "imgs" / name).mkdir(parents=True)
        for i in range(10):
            arr = rng.integers(0, 60, size=(20, 20, 3), dtype=np.uint8)
            arr[..., channel] = 220
            Image.fromarray(arr).save(root / "imgs" / name / f"{i}.png")
    train_graph(
        GraphTrainingParams(
            package=_package("small_resnet_cnn", 2),
            dataset_path=str(root / "imgs"),
            output_dir=str(root / "model"),
            batch_size=8,
            num_epochs=4,
            learning_rate=3e-3,
        )
    )
    return root / "model", root / "imgs"


# ------------------------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------------------------


def test_evaluating_on_the_training_data_scores_only_the_held_out_rows(classifier: tuple[Path, Path]) -> None:
    model, data = classifier
    result = evaluate_graph_model(str(model), str(data))
    m = result["metrics"]
    assert result["split"] == "validation" and m["evaluated_samples"] == int(ROWS * 0.2)
    trained = json.loads((model / "metrics.json").read_text())
    assert m["accuracy"] == pytest.approx(trained["metrics"]["val_accuracy"], abs=1e-4)  # same rows as training
    matrix = result["confusion_matrix"]
    assert matrix["labels"] == ["no", "yes"] and sum(map(sum, matrix["matrix"])) == m["evaluated_samples"]
    assert set(result["per_class"]) == {"no", "yes"} and 0 < m["macro_f1"] <= 1
    assert result["samples"][0]["target"] in ("no", "yes") and result["samples"][0]["label"] in ("no", "yes")


def test_evaluating_on_new_data_scores_every_row(classifier: tuple[Path, Path], tmp_path: Path) -> None:
    model, _ = classifier
    fresh = tmp_path / "test.jsonl"
    _classification_frame(120, 9).to_json(fresh, orient="records", lines=True)
    result = evaluate_graph_model(str(model), str(fresh))
    assert result["split"] == "all" and result["metrics"]["evaluated_samples"] == 120
    assert result["metrics"]["accuracy"] > 0.8


def test_table_evaluation_slices_and_checks_leakage(classifier: tuple[Path, Path], tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.data import split_indices

    model, data = classifier
    held_out = evaluate_graph_model(str(model), str(data))
    assert held_out["leakage_check"]["status"] == "passed" and "the same feature values" in held_out["leakage_check"]["method"]
    assert {"Class: no", "Class: yes"} <= {s["name"] for s in held_out["slices"]}

    # A new table with three rows the model trained on, and a region column to slice by.
    frame = _classification_frame(ROWS, 1)
    _, train_idx = split_indices(ROWS, 0.2, 42)
    fresh = pd.concat([frame.iloc[train_idx[:3]], _classification_frame(57, 9)], ignore_index=True)
    fresh["region"] = ["north", "south", "east"] * 20
    fresh.to_csv(tmp_path / "fresh.csv", index=False)
    result = evaluate_graph_model(str(model), str(tmp_path / "fresh.csv"))
    check = result["leakage_check"]
    assert check["status"] == "failed" and check["exact"] == 3 and check["examples"] == ["row 0", "row 1", "row 2"]
    assert {"region: north", "region: south", "region: east"} <= {s["name"] for s in result["slices"]}

    refused = evaluate_graph_model(str(model), str(tmp_path / "fresh.csv"), may_read=lambda path: False)
    assert refused["leakage_check"]["status"] == "not_run" and "may read" in refused["leakage_check"]["method"]
    assert refused["slices"] == result["slices"]


def test_evaluation_explains_missing_columns_and_unknown_labels(classifier: tuple[Path, Path], tmp_path: Path) -> None:
    model, _ = classifier
    frame = _classification_frame(20, 3)
    frame.drop(columns=["f3"]).to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(GraphTrainingError, match="f3"):
        evaluate_graph_model(str(model), str(tmp_path / "a.csv"))
    frame.assign(label="maybe").to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(GraphTrainingError, match="maybe"):
        evaluate_graph_model(str(model), str(tmp_path / "b.csv"))


def test_regression_evaluation(tmp_path: Path) -> None:
    data = tmp_path / "r.csv"
    _regression_frame(400, 0).to_csv(data, index=False)
    train_graph(
        GraphTrainingParams(
            package=_package("mlp_regressor", 1),
            dataset_path=str(data),
            output_dir=str(tmp_path / "model"),
            learning_rate=3e-3,
            num_epochs=15,
            early_stopping_patience=0,
        )
    )
    _regression_frame(100, 5).to_csv(tmp_path / "test.csv", index=False)
    result = evaluate_graph_model(str(tmp_path / "model"), str(tmp_path / "test.csv"))
    assert result["task"] == "regression" and result["metrics"]["r2"] > 0.9
    assert {"mse", "rmse", "mae"} <= set(result["metrics"]) and "value" in result["samples"][0]


def test_image_folder_evaluation(image_model: tuple[Path, Path]) -> None:
    model, imgs = image_model
    result = evaluate_graph_model(str(model), str(imgs))
    assert result["split"] == "validation" and result["classes"] == ["blue", "red"]
    assert result["metrics"]["evaluated_samples"] == 4  # 20 images, 20% held out


# ------------------------------------------------------------------------------------------------------------------
# Optimization
# ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["quantization", "pruning", "bf16"])
def test_optimized_graph_models_load_and_keep_accuracy(
    classifier: tuple[Path, Path], tmp_path: Path, kind: str
) -> None:
    model, data = classifier
    result = optimize_graph_model(str(model), tmp_path / "opt", kind, target_sparsity=0.3, dataset_path=str(data))
    m = result["metrics"]
    assert result["model_format"] == graph_runtime.FORMAT
    assert m["accuracy_after"] >= m["accuracy_before"] - 0.1
    gm = graph_runtime.load(tmp_path / "opt")
    assert gm.info["format"] == result["format"]
    assert (tmp_path / "opt" / "source_metrics.json").exists() and graph_runtime.training_metrics(tmp_path / "opt")
    if kind == "quantization":
        assert m["quantized_layers"] == len(graph_runtime.linear_layer_names(graph_runtime.load(model).model))
        torch.load(tmp_path / "opt" / graph_runtime.QUANTIZED_FILE, weights_only=True)  # no pickled classes
        assert not (tmp_path / "opt" / graph_runtime.WEIGHTS_FILE).exists()
    elif kind == "pruning":
        assert m["sparsity"] == pytest.approx(0.3, abs=0.02)
    else:
        weights = load_file(str(tmp_path / "opt" / graph_runtime.WEIGHTS_FILE))
        assert all(v.dtype == torch.bfloat16 for v in weights.values() if v.is_floating_point())
    with pytest.raises(ValueError, match="already optimized"):
        optimize_graph_model(str(tmp_path / "opt"), tmp_path / "again", "pruning")


def test_quantization_needs_linear_layers(tmp_path: Path, classifier: tuple[Path, Path]) -> None:
    model, _ = classifier
    no_linear = tmp_path / "m"
    no_linear.mkdir()
    for name in ("spec.json", "metrics.json"):
        (no_linear / name).write_text((model / name).read_text())
    (no_linear / "model.py").write_text(
        "import torch\nfrom torch import nn\n\ndef build_model():\n    return nn.Sequential(nn.Identity())\n"
    )
    from safetensors.torch import save_file

    save_file({}, str(no_linear / graph_runtime.WEIGHTS_FILE))
    with pytest.raises(ValueError, match="has none; use pruning"):
        optimize_graph_model(str(no_linear), tmp_path / "out", "quantization")


# ------------------------------------------------------------------------------------------------------------------
# Serving (the generated server, run in-process)
# ------------------------------------------------------------------------------------------------------------------


def _server(ctx: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("MODEL_DIR", str(ctx / "model"))
    monkeypatch.syspath_prepend(str(ctx))
    for name in ("server", "graph_runtime", "server_metrics", "input_stats", "audio_mel"):
        sys.modules.pop(name, None)
    module = importlib.import_module("server")
    monkeypatch.setitem(sys.modules, "server", module)
    return TestClient(module.app)


def test_a_body_that_is_not_json_is_refused_and_not_counted_as_an_error(
    classifier: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ISS-0464: an image uploaded as a form made the server answer 500, which opened error-rate alerts."""
    from backend.core.engines.ml.serving.deploy import build_context

    client = _server(build_context(str(classifier[0]), tmp_path / "ctx"), monkeypatch)
    upload = client.post("/predict", files={"file": ("a.png", b"\x89PNG\xff\xfe")})
    assert upload.status_code == 422 and upload.json()["detail"][0]["loc"][0] == "body"
    assert client.get("/metrics").json()["errors"] == 0


def test_graph_server_predicts_table_rows(
    classifier: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.ml.serving.deploy import build_context, usage

    model, data = classifier
    optimized = optimize_graph_model(str(model), tmp_path / "q", "quantization")["model_path"]
    ctx = build_context(optimized, tmp_path / "ctx")
    dockerfile = (ctx / "Dockerfile").read_text()
    assert "COPY graph_runtime.py input_stats.py server.py server_metrics.py /app/" in dockerfile
    assert "transformers" not in dockerfile
    # The training input reference travels with the optimized copy into the image (ISS-0167).
    assert (ctx / "model" / "input_reference.json").is_file() and (ctx / "input_stats.py").is_file()
    client = _server(ctx, monkeypatch)

    info = client.get("/info").json()
    assert info["task"] == "classification" and info["classes"] == ["no", "yes"]
    assert info["endpoints"] == ["/predict"] and info["optimization"]["format"] == "quantized_state_dict"
    assert info["device"] == "cpu"  # an int8 model stays on the CPU whatever DEVICE says

    frame = pd.read_csv(data).head(4)
    rows = frame.drop(columns=["label"]).to_dict(orient="records")
    by_name = client.post("/predict", json={"inputs": rows, "top_k": 2}).json()["predictions"]
    by_order = client.post("/predict", json={"inputs": [list(r.values()) for r in rows]}).json()["predictions"]
    assert [p["label"] for p in by_name] == [p["label"] for p in by_order]
    expected = graph_runtime.load(optimized).predict_rows(rows)
    assert [p["label"] for p in by_name] == [p["label"] for p in expected]
    assert len(by_name[0]["top"]) == 2

    bad = client.post("/predict", json={"inputs": [{"f0": 1.0}]})
    assert bad.status_code == 400 and "missing feature" in bad.json()["detail"]
    assert client.post("/predict", json={"inputs": []}).status_code == 400
    assert '"inputs"' in usage("http://localhost:1", optimized)["predict"]

    # Request metrics for the platform's collector (serving_metrics.py): 4 predictions, two 400s, none forwarded.
    metrics = client.get("/metrics").json()
    assert metrics["requests"] == 4 and metrics["errors"] == 0 and sum(metrics["latency_hist"]) == 4
    assert sum(metrics["class_counts"].values()) == 8 and metrics["forwarded"] == 0
    assert client.put("/_routing", json={"percent": 10}).status_code == 404  # no ROUTING_TOKEN in this container
    # Input statistics against the training reference: 8 rows counted per feature, their vectors kept (ISS-0167).
    reference = json.loads((ctx / "model" / "input_reference.json").read_text())
    assert set(metrics["input_hist"]) == set(reference["bins"]) == set(frame.columns) - {"label"}
    assert all(sum(counts) == 8 for counts in metrics["input_hist"].values())
    assert len(metrics["input_sample"]) == 8 and len(metrics["input_sample"][0]) == len(reference["bins"])


def test_graph_server_predicts_images(
    image_model: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.ml.serving.deploy import build_context

    model, imgs = image_model
    client = _server(build_context(str(model), tmp_path / "ctx"), monkeypatch)
    blobs = []
    for name in ("red", "blue"):
        buf = io.BytesIO()
        Image.open(next((imgs / name).iterdir())).save(buf, format="PNG")
        blobs.append(base64.b64encode(buf.getvalue()).decode())
    preds = client.post("/predict", json={"images": blobs}).json()["predictions"]
    assert [p["label"] for p in preds] == ["red", "blue"]
    # Image statistics against the training reference: brightness, contrast and the sizes sent (ISS-0167).
    reference = json.loads((model / "input_reference.json").read_text())
    assert set(reference["bins"]) == {"brightness", "contrast", "width", "height"}
    assert sum(reference["counts"]["brightness"]) == len(reference["sample"]) == 16  # the training split (80 %)
    assert sum(reference["counts"]["width"]) == 20 and reference["bins"]["width"] == [20.0]  # every file is 20 wide
    metrics = client.get("/metrics").json()
    assert all(sum(metrics["input_hist"][name]) == 2 for name in reference["bins"])
    assert len(metrics["input_sample"]) == 2 and len(metrics["input_sample"][0]) == 6  # mean and std of 3 channels
    assert client.post("/predict", json={"images": ["not base64!"]}).status_code == 400
    unreadable = client.post("/predict", json={"images": [base64.b64encode(b"not a picture").decode()]})
    assert unreadable.status_code == 400
    assert unreadable.json()["detail"].startswith("image 1 is not a picture") and "BytesIO" not in unreadable.text
    assert client.post("/predict", json={"inputs": [[1, 2]]}).status_code == 400  # rows sent to an image model
    no_audio = client.post("/predict", json={"audio": blobs})  # trained on images, not on audio clips
    assert no_audio.status_code == 400 and "not trained on audio" in no_audio.json()["detail"]
    not_video = client.post("/predict", json={"clips": [blobs]})  # trained on images, not on video frames
    assert not_video.status_code == 400 and "not trained on video frames" in not_video.json()["detail"]


def test_a_graph_model_serves_on_a_gpu_unless_it_runs_on_the_cpu_only(
    classifier: tuple[Path, Path], tmp_path: Path
) -> None:
    from backend.core.engines.ml.serving.deploy import DeploymentError, build_context

    model, data = classifier
    dockerfile = (build_context(str(model), tmp_path / "gpu", gpu=True) / "Dockerfile").read_text()
    assert "pip install torch==" in dockerfile and "download.pytorch.org" not in dockerfile  # the CUDA wheels
    quantized = optimize_graph_model(str(model), tmp_path / "q", "quantization")["model_path"]
    with pytest.raises(DeploymentError, match="quantized to int8 serves on the CPU"):
        build_context(quantized, tmp_path / "ctx", gpu=True)
    gm = graph_runtime.load(quantized).to("cuda")  # int8 layers are CPU kernels: the model stays where it is
    assert gm.runs_on_cpu_only and gm.device == "cpu"
    rows = pd.read_csv(data).head(3).drop(columns=["label"]).to_dict(orient="records")
    assert len(gm.predict_rows(rows)) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_a_graph_model_predicts_the_same_on_the_gpu(classifier: tuple[Path, Path]) -> None:
    model, data = classifier
    rows = pd.read_csv(data).head(16).drop(columns=["label"]).to_dict(orient="records")
    on_cpu = graph_runtime.load(model)
    on_gpu = graph_runtime.load(model).to("cuda")
    assert on_gpu.device == "cuda" and next(on_gpu.model.parameters()).is_cuda
    cpu_out, gpu_out = on_cpu.forward(on_cpu.tabular_array(rows)), on_gpu.forward(on_gpu.tabular_array(rows))
    assert gpu_out.device.type == "cpu" and torch.allclose(cpu_out, gpu_out, atol=1e-4)


# ------------------------------------------------------------------------------------------------------------------
# Pipeline handlers and wiring
def test_training_records_macro_scores_each_epoch(classifier: tuple[Path, Path]) -> None:
    model, _ = classifier
    trained = json.loads((model / "metrics.json").read_text())
    for key in ("val_macro_f1", "val_macro_precision", "val_macro_recall", "val_weighted_f1"):
        assert 0 <= trained["metrics"][key] <= 1 and key in trained["history"][-1]


@pytest.mark.asyncio
async def test_evaluation_pass_criteria_gate_the_step(
    classifier: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.common.job_models import EvaluationJob
    from backend.core.features.stages.evaluation import CriteriaNotMetError, EvaluationHandler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    model, data = classifier

    met = EvaluationJob()
    met.config.model_path, met.config.dataset_path = str(model), str(data)
    met.config.criteria = "accuracy >= 0.5, macro_precision > 0"
    result = await EvaluationHandler().execute(met)
    assert result["criteria_passed"] is True and result["summary"].endswith("; criteria met")
    assert json.loads(Path(result["report_path"]).read_text())["criteria"][1]["metric"] == "macro_precision"

    missed = EvaluationJob()
    missed.config.model_path, missed.config.dataset_path = str(model), str(data)
    missed.config.criteria = "accuracy >= 1.01"
    with pytest.raises(CriteriaNotMetError, match=r"accuracy is .*, wanted >= 1\.01"):
        await EvaluationHandler().execute(missed)

    recorded = EvaluationJob()  # not failing: the result says so, and a later step's run_if reads criteria_passed
    recorded.config.model_path, recorded.config.dataset_path = str(model), str(data)
    recorded.config.criteria, recorded.config.fail_on_criteria = "accuracy >= 1.01", False
    result = await EvaluationHandler().execute(recorded)
    assert result["criteria_passed"] is False and "criteria not met: accuracy is" in result["summary"]


# ------------------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluation_and_optimization_handlers_accept_graph_models(
    classifier: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.common.job_models import EvaluationJob, OptimizationJob
    from backend.core.features.stages.evaluation import EvaluationHandler
    from backend.core.features.stages.optimization import OptimizationHandler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")
    model, data = classifier

    ev = EvaluationJob()
    ev.config.model_path, ev.config.dataset_path = str(model), str(data)
    result = await EvaluationHandler().execute(ev)
    assert result["summary"].startswith("accuracy") and "validation samples" in result["summary"]
    assert Path(result["report_path"]).exists() and ev.config.evaluation_results["accuracy"] > 0.8

    opt = OptimizationJob()
    opt.config.input_model_path, opt.config.dataset_path = str(model), str(data)
    opt.config.optimization_type = "quantization"
    result = await OptimizationHandler().execute(opt)
    assert "accuracy" in result["summary"] and graph_runtime.is_graph_model(opt.config.output_model_path)


def test_a_training_step_supplies_its_dataset_downstream() -> None:
    from backend.core.pipeline.engine.artifact_resolver import _output_of

    class Node:
        type = "model_training"
        metadata = {"output": {"model_path": "/m", "dataset_path": "/d.csv"}}

    assert _output_of(Node(), "data") == "/d.csv" and _output_of(Node(), "model") == "/m"


def _export_onnx(model: Path, output: Path, data: Path | None = None) -> dict[str, Any]:
    from first_party_plugins import registered

    from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS, run_method

    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    with registered("modelwright-onnx"):
        method = OPTIMIZATIONS.get("onnx")
        return run_method(method, str(model), output, 0.5, str(data) if data else None, lambda p, m: None)


def test_onnx_export_runs_evaluates_and_deploys(
    classifier: tuple[Path, Path], image_model: tuple[Path, Path], tmp_path: Path
) -> None:
    """ISS-0006: ONNX export (the onnx plugin) is an optimization of graph models, checked with onnxruntime."""
    from backend.core.engines.ml.serving.deploy import DeploymentError, build_context

    model_dir, data = classifier
    result = _export_onnx(model_dir, tmp_path / "onnx", data)
    assert result["optimization_type"] == "onnx"  # the id it had in the core: saved pipelines keep working
    assert result["format"] == "onnx"
    assert result["metrics"]["onnx_max_abs_diff"] < 1e-3
    assert result["metrics"]["accuracy_after"] == pytest.approx(result["metrics"]["accuracy_before"], abs=0.01)

    gm = graph_runtime.load(tmp_path / "onnx")
    assert isinstance(gm.model, graph_runtime.OnnxModule)
    assert gm.parameters() == graph_runtime.load(model_dir).parameters()
    rows = [{f"f{i}": float(i % 3) for i in range(FEATURES)} for _ in range(7)]  # a batch size never exported
    assert len(gm.predict_rows(rows)) == 7
    assert evaluate_graph_model(str(tmp_path / "onnx"), str(data))["metrics"]["accuracy"] > 0.8

    dockerfile = (build_context(str(tmp_path / "onnx"), tmp_path / "ctx") / "Dockerfile").read_text()
    assert "onnxruntime==" in dockerfile and (tmp_path / "ctx" / "model" / "model.onnx").exists()
    with pytest.raises(DeploymentError, match="exported to ONNX serves on the CPU"):  # CPU provider only
        build_context(str(tmp_path / "onnx"), tmp_path / "gpu-ctx", gpu=True)

    images = _export_onnx(image_model[0], tmp_path / "img-onnx")
    assert images["metrics"]["onnx_max_abs_diff"] < 1e-3


def test_onnx_export_is_refused_for_language_models(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Model Studio graph"):
        _export_onnx(tmp_path, tmp_path / "out")
