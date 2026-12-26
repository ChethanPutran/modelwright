"""Optimize a model trained from a Model Studio graph: the same three methods as for language models.

    quantization     dynamic int8 of the Linear layers; saved as a quantized state dict (no pickled classes)
    pruning          global L1 magnitude pruning of Linear and Conv weights, made permanent
    half_precision   weights stored in bfloat16
    onnx             ``model.onnx`` from the ``torch.export``-based exporter, batch dimension dynamic, checked
                     against the PyTorch model with onnxruntime

The output folder is a complete graph model (``model.py``, ``spec.json``, ``graph.json``, weights,
``optimization.json``); the source's ``metrics.json`` is kept as ``source_metrics.json``. With a dataset, the task
metric (accuracy or R²) is compared before and after.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
from backend.core.engines.ml.optimization.estimator_model import optimize_estimator_model
from backend.core.engines.ml.optimization.optimize import dir_size, normalize_optimization_type
from backend.core.engines.ml.runtime import estimator_runtime, graph_runtime, input_stats

COPIED_FILES = (
    graph_runtime.MODEL_FILE,
    graph_runtime.SPEC_FILE,
    "graph.json",
    "objective.py",
    input_stats.REFERENCE_FILE,
)


def _prunable(model: Any) -> list[tuple[Any, str]]:
    from torch import nn

    kinds = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    return [(m, "weight") for m in model.modules() if isinstance(m, kinds)]


ONNX_TOLERANCE = 1e-3


def export_onnx(gm: graph_runtime.GraphModel, path: Path) -> dict[str, Any]:
    """Export with a dynamic batch dimension and check the ONNX model gives the same outputs (ISS-0006)."""
    import numpy as np
    import onnxruntime as ort
    import torch

    if gm.kind in (graph_runtime.RECORDS_KIND, graph_runtime.SEQ2SEQ_KIND, *graph_runtime.LM_KINDS):
        raise ValueError("ONNX export takes one float input; use int8, pruning or bf16 for this model")
    model = gm.model.eval()
    example = gm.example_input(2)
    batch = torch.export.Dim("batch", min=1)
    try:
        program = torch.onnx.export(model, (example,), dynamo=True, dynamic_shapes=({0: batch},),
                                    input_names=["x"], output_names=["y"])
    except Exception as exc:  # the exporter raises many types; the message says which operator failed
        raise ValueError(f"ONNX export failed: {exc}") from exc
    if program is None:  # only when exporting to a file directly, which this does not do
        raise ValueError("ONNX export produced no program")
    program.save(str(path))
    check = gm.example_input(5)  # a batch size the export did not see
    with torch.no_grad():
        expected = model(check).float().numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": check.numpy()})[0]
    diff = float(np.abs(got - expected).max())
    if diff > ONNX_TOLERANCE:
        raise ValueError(f"The ONNX model differs from the PyTorch model by up to {diff:.2e}; not saved")
    return {
        "format": "onnx",
        "file": graph_runtime.ONNX_FILE,
        "opset": int(program.model.opset_imports.get("", 0)),
        "max_abs_diff": round(diff, 8),
        "parameters": gm.parameters(),
        "torch_version": torch.__version__,
    }


def optimize_graph_model(
    input_model_path: str,
    output_dir: Path,
    optimization_type: str = "quantization",
    target_sparsity: float = 0.5,
    dataset_path: str | None = None,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    if estimator_runtime.is_estimator_model(input_model_path):  # scikit-learn model: only an ONNX export applies
        return optimize_estimator_model(
            input_model_path, output_dir, optimization_type, target_sparsity, dataset_path, report
        )
    report = report or (lambda p, m: None)
    kind = normalize_optimization_type(optimization_type)
    report(5, f"Loading graph model {input_model_path}")
    src = Path(input_model_path)
    gm = graph_runtime.load(src)
    if gm.info.get("format"):
        raise ValueError(f"{input_model_path} is already optimized ({gm.info['format']})")
    size_before = dir_size(src)
    latency_before = graph_runtime.latency_ms(gm)
    output_dir.mkdir(parents=True, exist_ok=True)

    report(30, f"Applying {kind}")
    model = gm.model
    details: dict[str, Any] = {}
    if kind == "quantization":
        layers = graph_runtime.linear_layer_names(model)
        if not layers:
            raise ValueError(
                "Dynamic int8 quantization covers Linear layers and this graph has none; use pruning or half_precision"
            )
        qmodel = graph_runtime.quantize_dynamic(model, layers)
        torch.save(qmodel.state_dict(), output_dir / graph_runtime.QUANTIZED_FILE)
        info: dict[str, Any] = {
            "format": "quantized_state_dict",
            "file": graph_runtime.QUANTIZED_FILE,
            "method": "dynamic_int8",
            "layers": layers,
            "torch_version": torch.__version__,
        }
        details["quantized_layers"] = len(layers)
    elif kind == "pruning":
        import torch.nn.utils.prune as prune

        layers_p = _prunable(model)
        if not layers_p:
            raise ValueError("Pruning covers Linear and Conv layers and this graph has none")
        prune.global_unstructured(layers_p, pruning_method=prune.L1Unstructured, amount=float(target_sparsity))
        remove: Any = prune.remove  # untyped in torch
        for m, name in layers_p:
            remove(m, name)
        zeros = sum(int((m.weight == 0).sum()) for m, _ in layers_p)
        total = sum(m.weight.numel() for m, _ in layers_p)
        save_file(
            {k: v.contiguous() for k, v in model.state_dict().items()}, str(output_dir / graph_runtime.WEIGHTS_FILE)
        )
        info = {"format": "pruned", "method": "global_l1_unstructured", "target_sparsity": target_sparsity}
        details.update({"sparsity": round(zeros / max(1, total), 4), "pruned_layers": len(layers_p)})
    elif kind == "onnx":
        info = export_onnx(gm, output_dir / graph_runtime.ONNX_FILE)
        details["onnx_max_abs_diff"] = info["max_abs_diff"]
        details["opset"] = info["opset"]
    else:
        state = {
            k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
            for k, v in model.state_dict().items()
        }
        save_file(state, str(output_dir / graph_runtime.WEIGHTS_FILE))
        info = {"format": "half_precision", "dtype": "bfloat16"}

    for name in COPIED_FILES:
        if (src / name).is_file():
            shutil.copy(src / name, output_dir / name)
    if (src / graph_runtime.TOKENIZER_DIR).is_dir():  # a text model encodes its inputs with it
        shutil.copytree(src / graph_runtime.TOKENIZER_DIR, output_dir / graph_runtime.TOKENIZER_DIR, dirs_exist_ok=True)
    if (src / "metrics.json").is_file():
        shutil.copy(src / "metrics.json", output_dir / "source_metrics.json")
    (output_dir / graph_runtime.OPTIMIZATION_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")

    report(70, "Measuring the optimized model")
    optimized = graph_runtime.load(output_dir)  # also proves the folder loads
    latency_after = graph_runtime.latency_ms(optimized)
    size_after = dir_size(output_dir)
    metrics: dict[str, Any] = {
        "size_before_mb": round(size_before / 1e6, 4),
        "size_after_mb": round(size_after / 1e6, 4),
        "compression_ratio": round(size_before / max(1, size_after), 2),
        "latency_before_ms": latency_before,
        "latency_after_ms": latency_after,
        "speedup": round(latency_before / max(latency_after, 1e-6), 2),
        **details,
    }
    if dataset_path:
        report(80, "Comparing the task metric before and after")
        name = "accuracy" if gm.task == "classification" else "r2"
        try:
            before = evaluate_graph_model(input_model_path, dataset_path)["metrics"]
            after = evaluate_graph_model(str(output_dir), dataset_path)["metrics"]
            metrics.update({f"{name}_before": before[name], f"{name}_after": after[name]})
        except ValueError as exc:
            metrics["quality_note"] = f"could not compare {name}: {exc}"
    return {
        "model_path": str(output_dir),
        "output_path": str(output_dir),
        "optimization_type": kind,
        "format": info["format"],
        "model_format": graph_runtime.FORMAT,
        "task": gm.task,
        "metrics": metrics,
    }


def quality_change(metrics: dict[str, Any]) -> str:
    """``", accuracy 0.93 → 0.92"`` when the comparison ran, else empty."""
    for name, label in (("accuracy", "accuracy"), ("r2", "R²")):
        if f"{name}_after" in metrics:
            return f", {label} {metrics[f'{name}_before']} → {metrics[f'{name}_after']}"
    return ""
