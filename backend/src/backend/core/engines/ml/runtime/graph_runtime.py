"""Load and run a model trained from a Model Studio graph (``model_format: mgir-pytorch``).

Standalone on purpose: it imports only numpy, torch, safetensors and Pillow, never ``backend``. The deployment image
copies this file next to its server, so evaluation here and predictions in the container turn raw inputs into tensors
with the same code.

A trained model folder holds ``model.py`` (generated), ``weights.safetensors``, ``spec.json`` (inputs, classes,
standardisation) and ``metrics.json``. An optimized copy adds ``optimization.json``:

    pruned               weights.safetensors with zeroed weights
    half_precision       weights.safetensors in bfloat16 (run in float32)
    quantized_state_dict weights.quantized.pt: the state dict of a dynamically int8-quantized model, loaded with
                         ``torch.load(weights_only=True)`` into a freshly quantized module (no pickled classes)
    onnx                 model.onnx (batch dimension dynamic), run with onnxruntime when it is installed
"""

from __future__ import annotations

import json
import types
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "mgir-pytorch"
SPEC_FILE = "spec.json"
MODEL_FILE = "model.py"
WEIGHTS_FILE = "weights.safetensors"
QUANTIZED_FILE = "weights.quantized.pt"
ONNX_FILE = "model.onnx"
OPTIMIZATION_FILE = "optimization.json"
METRICS_FILES = ("metrics.json", "source_metrics.json")
GRAYSCALE_CHANNELS = 1
TEXT_KIND = "text"  # spec kind of a model whose input is token ids read from text
TOKENIZER_DIR = "tokenizer"  # the tokenizer a text model was trained with (absent for UTF-8 bytes)


class GraphInputError(ValueError):
    """Inputs that do not match what the model was trained on."""


def is_graph_model(path: str | Path) -> bool:
    p = Path(path)
    return (p / SPEC_FILE).is_file() and (p / MODEL_FILE).is_file()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def training_metrics(model_dir: str | Path) -> dict[str, Any]:
    """The training result saved with the model (``source_metrics.json`` for an optimized copy)."""
    for name in METRICS_FILES:
        found = read_json(Path(model_dir) / name)
        if found:
            return found
    return {}


def build_model(model_dir: str | Path) -> Any:
    """Instantiate the generated module with fresh weights."""
    source = (Path(model_dir) / MODEL_FILE).read_text(encoding="utf-8")
    module = types.ModuleType("mgir_model")
    exec(compile(source, f"<mgir:{MODEL_FILE}>", "exec"), module.__dict__)  # code the platform generated
    return module.build_model()


def linear_layer_names(model: Any) -> list[str]:
    from torch import nn

    return [name for name, m in model.named_modules() if isinstance(m, nn.Linear)]


def quantize_dynamic(model: Any, layers: Sequence[str]) -> Any:
    import torch

    quantize: Any = torch.ao.quantization.quantize_dynamic  # untyped in torch
    return quantize(model, set(layers), dtype=torch.qint8)


def image_array(img: Any, size: Sequence[int]) -> np.ndarray:
    """A PIL image as a float32 ``[C, H, W]`` array in ``[0, 1]``, resized to ``size`` (``[C, H, W]``)."""
    channels, height, width = (int(v) for v in size)
    mode = "L" if channels == GRAYSCALE_CHANNELS else "RGB"
    arr = np.asarray(img.convert(mode).resize((width, height)), dtype=np.float32) / 255.0
    return arr[None] if channels == GRAYSCALE_CHANNELS else arr.transpose(2, 0, 1)


def clip_frame_indices(count: int, frames: int) -> list[int]:
    """``frames`` evenly spaced frame numbers of a clip of ``count`` frames (repeated when the clip is shorter)."""
    return [int(i) for i in np.linspace(0, count - 1, frames).round()] if count else []


def normalise_images(x: np.ndarray, mean: Sequence[float] | None, std: Sequence[float] | None) -> np.ndarray:
    """``[N, C, H, W]`` pixels in ``[0, 1]`` normalised per channel (the dataset manifest's normalisation, ISS-0157).

    No statistics leave the pixels as they are. Three-channel statistics on a one-channel input use their average."""
    if not mean or not std:
        return x.astype(np.float32)
    channels = x.shape[1]
    m, s = np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)
    if len(m) != channels:
        m, s = np.full(channels, m.mean(), np.float32), np.full(channels, s.mean(), np.float32)
    out: np.ndarray = ((x - m[None, :, None, None]) / s[None, :, None, None]).astype(np.float32)
    return out


@dataclass
class GraphModel:
    model: Any
    spec: dict[str, Any]
    info: dict[str, Any] = field(default_factory=dict)
    directory: Path = Path()
    device: str = "cpu"

    @property
    def runs_on_cpu_only(self) -> bool:
        """ONNX Runtime sessions here use the CPU provider and int8 (dynamically quantized) layers are CPU kernels."""
        return isinstance(self.model, OnnxModule) or self.info.get("format") == "quantized_state_dict"

    def to(self, device: str) -> GraphModel:
        """Move the model to ``device`` (e.g. ``cuda``); a CPU-only model stays on the CPU."""
        if not self.runs_on_cpu_only and device != self.device:
            self.model.to(device)
            self.device = device
        return self

    @property
    def task(self) -> str:
        return str(self.spec.get("task", "regression"))

    @property
    def classes(self) -> list[str]:
        return list(self.spec.get("classes") or [])

    @property
    def kind(self) -> str:
        return str(self.spec.get("kind", "tabular"))

    def parameters(self) -> int:
        if isinstance(self.model, OnnxModule):
            return int(self.info.get("parameters", 0))
        return sum(p.numel() for p in self.model.parameters()) + sum(
            int(w.numel()) for _, w in _packed_weights(self.model)
        )

    def example_input(self, batch: int = 1) -> Any:
        import torch

        if self.kind in ("image_folder", "video_clips"):  # [C, H, W], or [C, T, H, W] for clips
            return torch.rand(batch, *[int(v) for v in self.spec["image_size"]])
        if self.kind == TEXT_KIND:  # token ids [B, T]
            return torch.zeros(batch, int(self.spec["text"]["length"]), dtype=torch.long)
        return torch.randn(batch, len(self.spec.get("features") or []))

    def standardise(self, x: np.ndarray) -> np.ndarray:
        mean, std = self.spec.get("mean"), self.spec.get("std")
        if mean and std:
            x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
        return x.astype(np.float32)

    def tabular_array(self, rows: Sequence[Any]) -> np.ndarray:
        """Rows as dicts keyed by feature name, or as lists in feature order; standardised like training."""
        features = list(self.spec.get("features") or [])
        if self.kind != "tabular":
            raise GraphInputError("This model takes images, not table rows")
        out = np.empty((len(rows), len(features)), dtype=np.float32)
        for i, row in enumerate(rows):
            if isinstance(row, dict):
                missing = [f for f in features if f not in row]
                if missing:
                    raise GraphInputError(f"Row {i} is missing feature(s): {', '.join(missing[:8])}")
                values = [row[f] for f in features]
            else:
                values = list(row)
                if len(values) != len(features):
                    raise GraphInputError(f"Row {i} has {len(values)} values; the model needs {len(features)}")
            try:
                out[i] = np.asarray(values, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise GraphInputError(f"Row {i} has a non-numeric value: {exc}") from exc
        if np.isnan(out).any():
            raise GraphInputError("Inputs contain missing values")
        return self.standardise(out)

    def text_array(self, texts: Sequence[str]) -> np.ndarray:
        """Texts as ``[N, T]`` token ids, encoded, truncated and padded as in training."""
        if self.kind != TEXT_KIND:
            raise GraphInputError("This model does not take text")
        from backend.core.engines.ml.modalities.text.classification import encode_texts  # text models only
        from backend.core.engines.ml.modalities.text.codec import load_codec

        saved = self.spec["text"].get("tokenizer") or "bytes"
        codec = load_codec(saved if saved == "bytes" else self.directory / saved)
        return encode_texts(codec, [str(t) for t in texts], int(self.spec["text"]["length"]))

    def predict_texts(self, texts: Sequence[str], top_k: int = 3) -> list[dict[str, Any]]:
        return self.predictions(self.forward(self.text_array(texts)), top_k)

    def image_array(self, images: Sequence[Any]) -> np.ndarray:
        """PIL images as a ``[N, C, H, W]`` array, preprocessed like training."""
        if self.kind == "video_clips":
            raise GraphInputError("This model takes clips of frames ('clips'), not single images")
        if self.kind != "image_folder":
            raise GraphInputError("This model takes table rows, not images")
        size = self.spec["image_size"]
        if not images:
            return np.empty((0, *size), np.float32)
        return self.normalise_images(np.stack([image_array(img, size) for img in images]))

    def clip_array(self, clips: Sequence[Sequence[Any]]) -> np.ndarray:
        """Clips (lists of PIL frames) as a ``[N, C, T, H, W]`` array: ``T`` evenly spaced frames of each, as in
        training (``spec.image_size`` is ``[C, T, H, W]``)."""
        if self.kind != "video_clips":
            raise GraphInputError("This model was not trained on clips of frames")
        channels, frames, height, width = (int(v) for v in self.spec["image_size"])
        out = np.empty((len(clips), channels, frames, height, width), dtype=np.float32)
        for i, clip in enumerate(clips):
            if not clip:
                raise GraphInputError(f"Clip {i + 1} has no frames")
            picked = [clip[j] for j in clip_frame_indices(len(clip), frames)]
            out[i] = np.stack([image_array(f, (channels, height, width)) for f in picked], axis=1)
        return out

    def normalise_images(self, x: np.ndarray) -> np.ndarray:
        """Image pixels in ``[0, 1]`` normalised as in training (``spec.mean`` / ``spec.std`` per channel)."""
        return normalise_images(x, self.spec.get("mean"), self.spec.get("std"))

    def forward(self, x: np.ndarray, batch_size: int = 256) -> Any:
        import torch

        outs = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                chunk = torch.from_numpy(x[start : start + batch_size]).to(self.device)
                outs.append(self.model(chunk).float().cpu())
        return torch.cat(outs) if outs else torch.empty(0)

    def predictions(self, outputs: Any, top_k: int = 3) -> list[dict[str, Any]]:
        if self.task == "classification":
            probs = outputs.softmax(dim=-1)
            k = max(1, min(top_k, probs.shape[-1]))
            top = probs.topk(k, dim=-1)
            return [
                {
                    "label": self.classes[int(idx[0])],
                    "score": round(float(val[0]), 6),
                    "top": [
                        {"label": self.classes[int(i)], "score": round(float(v), 6)}
                        for v, i in zip(val, idx, strict=True)
                    ],
                }
                for val, idx in zip(top.values, top.indices, strict=True)
            ]
        rows = outputs.reshape(len(outputs), -1)
        if len(self.spec.get("targets") or []) > 1:  # several target columns, e.g. the next H steps of a forecast
            return [{"value": float(row[0]), "values": [float(v) for v in row]} for row in rows]
        return [{"value": float(v)} for v in rows[:, 0]]

    def predict_rows(self, rows: Sequence[Any], top_k: int = 3) -> list[dict[str, Any]]:
        return self.predictions(self.forward(self.tabular_array(rows)), top_k)

    def predict_images(self, images: Sequence[Any], top_k: int = 3) -> list[dict[str, Any]]:
        return self.predictions(self.forward(self.image_array(images)), top_k)


class OnnxModule:
    """An ONNX Runtime session behind the small part of the ``nn.Module`` interface this file uses."""

    def __init__(self, path: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise GraphInputError("This model was exported to ONNX; install onnxruntime to run it") from exc
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, x: Any) -> Any:
        import torch

        out = self.session.run(None, {self.input_name: x.detach().cpu().numpy().astype(np.float32)})[0]
        return torch.from_numpy(out)

    def eval(self) -> OnnxModule:
        return self

    def named_modules(self) -> list[tuple[str, Any]]:
        return []


def _packed_weights(model: Any) -> list[tuple[str, Any]]:
    """Weights of dynamically quantized Linear layers (they are not ``parameters()``)."""
    out = []
    for name, m in model.named_modules():
        weight = getattr(m, "weight", None)
        if callable(weight) and "quantized" in type(m).__module__:
            out.append((name, weight()))
    return out


def load(model_dir: str | Path) -> GraphModel:
    """Load a trained (or optimized) graph model in eval mode."""
    import torch
    from safetensors.torch import load_file

    model_dir = Path(model_dir)
    if not is_graph_model(model_dir):
        raise GraphInputError(f"{model_dir} is not a Model Studio graph model (no {SPEC_FILE} / {MODEL_FILE})")
    spec = read_json(model_dir / SPEC_FILE)
    if spec.get("format") == "mgir-sklearn":  # an estimator graph (scikit-learn), loaded by its own runtime
        from backend.core.engines.ml.runtime import estimator_runtime  # in-platform only: images use server_estimator

        return estimator_runtime.load(model_dir)  # type: ignore[return-value]
    info = read_json(model_dir / OPTIMIZATION_FILE)
    if info.get("format") == "onnx":
        return GraphModel(OnnxModule(model_dir / info.get("file", ONNX_FILE)), spec, info, model_dir)
    model = build_model(model_dir)
    if info.get("format") == "quantized_state_dict":
        model = quantize_dynamic(model, info.get("layers") or [])
        state = torch.load(model_dir / info.get("file", QUANTIZED_FILE), weights_only=True, map_location="cpu")
    else:
        state = load_file(str(model_dir / WEIGHTS_FILE))
        state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    model.load_state_dict(state)
    return GraphModel(model.eval(), spec, info, model_dir)


def latency_ms(gm: GraphModel, batch: int = 32, runs: int = 5) -> float:
    import time

    import torch

    x = gm.example_input(batch)
    with torch.no_grad():
        gm.model(x)
        t = time.perf_counter()
        for _ in range(runs):
            gm.model(x)
    return round(1000 * (time.perf_counter() - t) / runs, 3)
