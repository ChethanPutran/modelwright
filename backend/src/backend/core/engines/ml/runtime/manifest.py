"""What a saved model folder holds (D31 §3): one place that tells the formats apart.

Imports only its sibling runtime modules, never ``backend``, so a model server's image can carry it. The loaders keep
their own checks of what they read; which format a folder is, and in what order that is asked, is decided here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import estimator_runtime, graph_runtime, pipeline_runtime, prompt_runtime, vlm_runtime

Kind = Literal["assembled", "graph", "estimator", "vision_language", "language"]


@dataclass(frozen=True)
class Manifest:
    kind: Kind
    variant: str = ""  # optimization.json's format ("quantized_state_dict", "onnx", ...); empty when not optimized
    soft_prompt: bool = False  # a language model tuned by a learned prompt: its weights are in base/

    @property
    def is_graph(self) -> bool:
        """A Model Studio graph, PyTorch or scikit-learn."""
        return self.kind in ("graph", "estimator")


def describe(folder: str | Path) -> Manifest:
    """The manifest of ``folder``. A folder nothing else recognises is a language model, and fails when it is loaded."""
    path = Path(folder)
    variant = str(graph_runtime.read_json(path / graph_runtime.OPTIMIZATION_FILE).get("format") or "")
    if (path / pipeline_runtime.PIPELINE_FILE).is_file():
        return Manifest("assembled", variant)
    if graph_runtime.is_graph_model(path):
        return Manifest("estimator" if estimator_runtime.is_estimator_model(path) else "graph", variant)
    if vlm_runtime.is_vlm_model(path):
        return Manifest("vision_language", variant)
    return Manifest("language", variant, prompt_runtime.is_prompt_model(path))
