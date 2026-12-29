"""ONNX export of a model trained from a Model Studio graph: ``model.onnx`` from the ``torch.export``-based exporter,
batch dimension dynamic, checked against the PyTorch model with ONNX Runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.core.engines.ml.runtime import graph_runtime

ONNX_TOLERANCE = 1e-3


def convert(gm: graph_runtime.GraphModel, output_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The conversion ``optimization.graph_model.convert_graph_model`` runs."""
    info = export_onnx(gm, output_dir / graph_runtime.ONNX_FILE)
    return info, {"onnx_max_abs_diff": info["max_abs_diff"], "opset": info["opset"]}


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
        program = torch.onnx.export(
            model, (example,), dynamo=True, dynamic_shapes=({0: batch},), input_names=["x"], output_names=["y"]
        )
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
