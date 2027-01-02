"""What a saved model folder holds (D31 §3): one place that tells the formats apart and names their components.

Imports only its sibling runtime modules, never ``backend``, so a model server's image can carry it. The loaders keep
their own checks of what they read; which format a folder is, and in what order that is asked, is decided here.

Trainers and optimizers ``record`` the manifest in ``pipeline.json``. A folder saved before that is described from its
files, and both ways answer the same.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from . import estimator_runtime, graph_runtime, pipeline_runtime, prompt_runtime, vlm_runtime

Kind = Literal["assembled", "graph", "estimator", "vision_language", "language"]
VERSION = 2  # of the recorded pipeline.json; an assembled model's own file has no "kind"

# The preprocessing, model and decode of each format whose folder does not name them itself (D31 §4).
_PARTS: dict[str, tuple[str, str, str]] = {
    "graph": ("graph_inputs", "graph_module", "graph_answer"),
    "estimator": ("table_columns", "sklearn_estimator", "graph_answer"),
    "vision_language": ("hf_processor", "hf_vision_language", "caption"),
    "language": ("hf_tokenizer", "hf_causal_lm", "generate"),
    "masked_language": ("hf_tokenizer", "hf_masked_lm", "fill_mask"),
}


@dataclass(frozen=True)
class Manifest:
    kind: Kind
    preprocess: tuple[str, ...] = ()
    model: str = ""
    decode: str = ""  # empty when an assembled model names none: the server answers with its default
    variant: str = ""  # optimization.json's format ("quantized_state_dict", "onnx", ...); empty when not optimized
    soft_prompt: bool = False  # a language model tuned by a learned prompt: its weights are in base/

    @property
    def is_graph(self) -> bool:
        """A Model Studio graph, PyTorch or scikit-learn."""
        return self.kind in ("graph", "estimator")


def describe(folder: str | Path) -> Manifest:
    """The manifest of ``folder``. A folder nothing else recognises is a language model, and fails when it is loaded."""
    path = Path(folder)
    if not (path / pipeline_runtime.PIPELINE_FILE).is_file():
        return _from_files(path)
    saved = vlm_runtime.read_json(path / pipeline_runtime.PIPELINE_FILE)
    kind = cast("Kind", saved.get("kind") or "assembled")
    return Manifest(
        kind,
        tuple(str(part.get("name") or "") for part in saved.get("preprocess") or []),
        _name(saved.get("model")),
        _name(saved.get("decode")),
        str(saved.get("variant") or "") if "kind" in saved else _variant(path),
        bool(saved.get("soft_prompt")),
    )


def record(folder: str | Path) -> None:
    """Write the manifest of a model just saved into ``folder``. An assembled model's own ``pipeline.json`` and a folder
    of a layout this reader does not know are left as they are."""
    path = Path(folder)
    target = path / pipeline_runtime.PIPELINE_FILE
    if target.is_file() and "kind" not in vlm_runtime.read_json(target):
        return
    manifest = _from_files(path)
    if manifest.kind == "language" and not (manifest.soft_prompt or (path / "config.json").is_file()):
        return
    saved: dict[str, Any] = {
        "version": VERSION,
        "kind": manifest.kind,
        "preprocess": [{"name": name} for name in manifest.preprocess],
        "model": {"name": manifest.model},
        "decode": {"name": manifest.decode},
        "variant": manifest.variant,
        "soft_prompt": manifest.soft_prompt,
    }
    target.write_text(json.dumps(saved, indent=2), encoding="utf-8")


def _name(part: Any) -> str:
    return str(part.get("name") or "") if isinstance(part, dict) else ""


def _variant(path: Path) -> str:
    return str(vlm_runtime.read_json(path / graph_runtime.OPTIMIZATION_FILE).get("format") or "")


def _from_files(path: Path) -> Manifest:
    soft_prompt = False
    kind: Kind = "language"
    if graph_runtime.is_graph_model(path):
        kind = "estimator" if estimator_runtime.is_estimator_model(path) else "graph"
    elif vlm_runtime.is_vlm_model(path):
        kind = "vision_language"
    else:
        soft_prompt = prompt_runtime.is_prompt_model(path)
    parts: str = kind
    if kind == "language":
        weights = path / prompt_runtime.BASE_DIR if soft_prompt else path
        architectures = vlm_runtime.read_json(weights / "config.json").get("architectures") or []
        if any(str(a).endswith("ForMaskedLM") for a in architectures):
            parts = "masked_language"
    preprocess, model, decode = _PARTS[parts]
    return Manifest(kind, (preprocess,), model, decode, _variant(path), soft_prompt)
