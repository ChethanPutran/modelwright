"""Optimisation of a scikit-learn estimator model (Model Studio estimator graph).

Quantization, pruning and half precision act on neural-network weights and do not apply, so they are refused with a
clear message. ONNX export is the one supported type: it writes ``model.onnx`` beside a copy of the model, for use
outside the platform (its own server keeps serving ``model.skops``), and needs the optional ``skl2onnx`` package.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.optimization.optimize import dir_size, normalize_optimization_type
from backend.core.engines.ml.runtime import estimator_runtime

ONNX_FILE = "model.onnx"


def optimize_estimator_model(
    input_model_path: str,
    output_dir: Path,
    optimization_type: str = "onnx",
    target_sparsity: float = 0.0,
    dataset_path: str | None = None,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    report = report or (lambda p, m: None)
    kind = normalize_optimization_type(optimization_type)
    if kind != "onnx":
        raise ValueError(
            f"{kind} applies to neural-network weights; scikit-learn estimator models support only onnx export"
        )
    if importlib.util.find_spec("skl2onnx") is None:
        raise ValueError(
            "ONNX export of an estimator model needs the optional package skl2onnx, which is not installed"
        )
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    report(5, f"Loading estimator model {input_model_path}")
    src = Path(input_model_path)
    em = estimator_runtime.load(src)
    if em.info.get("format"):
        raise ValueError(f"{input_model_path} is already optimized ({em.info['format']})")
    features = len(em.spec.get("features") or [])
    report(30, "Converting to ONNX")
    program = convert_sklearn(em.model, initial_types=[("x", FloatTensorType([None, features]))])
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, output_dir, dirs_exist_ok=True)
    (output_dir / ONNX_FILE).write_bytes(program.SerializeToString())
    info = {
        "format": "onnx",
        "file": ONNX_FILE,
        "note": "for runtimes outside the platform; model.skops is still served",
    }
    (output_dir / estimator_runtime.OPTIMIZATION_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    if (src / "metrics.json").is_file():
        shutil.copy(src / "metrics.json", output_dir / "source_metrics.json")
    before, after = dir_size(src), dir_size(output_dir)
    return {
        "model_path": str(output_dir),
        "output_path": str(output_dir),
        "optimization_type": kind,
        "format": "onnx",
        "model_format": estimator_runtime.FORMAT,
        "task": em.task,
        "metrics": {
            "size_before_mb": round(before / 1e6, 4),
            "size_after_mb": round(after / 1e6, 4),
            "compression_ratio": round(before / max(1, after), 2),
            "speedup": 1.0,
        },
    }
