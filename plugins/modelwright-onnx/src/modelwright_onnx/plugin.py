"""The plugin's entry point (group ``modelwright.plugins``): the optimization ``onnx``, under the id it had in the core,
so saved pipelines, exports and optimized models keep working (D27 §7)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.optimization.graph_model import convert_graph_model
from backend.core.engines.ml.optimization.methods import OptimizationMethod
from backend.core.engines.ml.runtime import estimator_runtime, graph_runtime
from backend.core.features.plugins.context import PluginContext

ID = "onnx"


def run(
    input_model_path: str,
    output_dir: Path,
    target_sparsity: float,
    dataset_path: str | None,
    report: Callable[[float, str], None],
) -> dict[str, Any]:
    """Export a graph model or a scikit-learn model of Model Studio (``target_sparsity`` is for pruning only)."""
    if estimator_runtime.is_estimator_model(input_model_path):
        from modelwright_onnx.estimator import export_estimator_model

        return export_estimator_model(input_model_path, output_dir, report)
    if not graph_runtime.is_graph_model(Path(input_model_path)):
        raise ValueError(
            "ONNX export is available for models trained from a Model Studio graph; for language models use "
            "quantization, pruning or half_precision"
        )
    from modelwright_onnx.graph import convert

    return convert_graph_model(input_model_path, output_dir, ID, convert, dataset_path=dataset_path, report=report)


def register(context: PluginContext) -> None:
    context.register_optimization(OptimizationMethod(ID, "ONNX export (Model Studio graph models)", run))
