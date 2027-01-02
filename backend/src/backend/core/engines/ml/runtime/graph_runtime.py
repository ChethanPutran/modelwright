"""Load and run a model trained from a Model Studio graph (``model_format: mgir-pytorch``).

Standalone on purpose: it imports only numpy, torch, safetensors and Pillow (and ``tokenizers`` for a text model trained
with a tokenizer), never ``backend``. The deployment image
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
LM_KINDS = ("language_model", "masked_language_model")  # spec kinds of graph language models (token ids in and out)
TOKENIZER_DIR = "tokenizer"  # the tokenizer a text model was trained with (absent for UTF-8 bytes)
BYTES = "bytes"
BYTE_VALUES = 256  # byte ids 0-255; training's byte codec puts end of text, mask and padding after them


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
    """The Linear layers dynamic int8 quantization may replace: not the output projection of
    ``nn.MultiheadAttention`` (library nodes, models generated before our own attention), which it reads as a plain
    weight; torch marks it ``NonDynamicallyQuantizableLinear``."""
    from torch import nn

    keep = nn.modules.linear.NonDynamicallyQuantizableLinear
    return [name for name, m in model.named_modules() if isinstance(m, nn.Linear) and not isinstance(m, keep)]


def quantize_dynamic(model: Any, layers: Sequence[str]) -> Any:
    import torch

    quantize: Any = torch.ao.quantization.quantize_dynamic  # untyped in torch
    quantized = quantize(model, set(layers), dtype=torch.qint8)
    for module in quantized.modules():
        # The encoder layer's inference fast path reads linear1.weight.device, but a quantized Linear's weight is a
        # method; torch skips that path for a layer with a forward pre-hook, so a no-op hook keeps it on the int8 path.
        if isinstance(module, torch.nn.TransformerEncoderLayer):
            module.register_forward_pre_hook(_keep_off_fast_path)
    return quantized


def _keep_off_fast_path(module: Any, args: Any) -> None:
    return None


def image_array(img: Any, size: Sequence[int]) -> np.ndarray:
    """A PIL image as a float32 ``[C, H, W]`` array in ``[0, 1]``, resized to ``size`` (``[C, H, W]``)."""
    channels, height, width = (int(v) for v in size)
    mode = "L" if channels == GRAYSCALE_CHANNELS else "RGB"
    arr = np.asarray(img.convert(mode).resize((width, height)), dtype=np.float32) / 255.0
    return arr[None] if channels == GRAYSCALE_CHANNELS else arr.transpose(2, 0, 1)


def clip_frame_indices(count: int, frames: int) -> list[int]:
    """``frames`` evenly spaced frame numbers of a clip of ``count`` frames (repeated when the clip is shorter)."""
    return [int(i) for i in np.linspace(0, count - 1, frames).round()] if count else []


def clip_array(clip: Sequence[Any], size: Sequence[int]) -> np.ndarray:
    """A list of PIL frames as ``[C, T, H, W]`` (``size``): ``T`` evenly spaced ones, in ``[0, 1]``."""
    channels, frames, height, width = (int(v) for v in size)
    picked = [clip[j] for j in clip_frame_indices(len(clip), frames)]
    return np.stack([image_array(f, (channels, height, width)) for f in picked], axis=1)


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


class TextCodec:
    """Text to token ids as training encoded it: UTF-8 bytes, or the saved ``tokenizer/tokenizer.json`` read with the
    ``tokenizers`` library (the engine of the fast tokenizer training used; no ``transformers`` in the image)."""

    def __init__(self, model_dir: Path, saved: str) -> None:
        self.tokenizer: Any = None
        if saved and saved != BYTES:
            from tokenizers import Tokenizer  # only for models trained with a tokenizer

            self.tokenizer = Tokenizer.from_file(str(model_dir / saved / "tokenizer.json"))

    def encode(self, text: str) -> list[int]:
        if self.tokenizer is None:
            return list(text.encode("utf-8"))
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return bytes(i for i in ids if 0 <= i < BYTE_VALUES).decode("utf-8", errors="replace")
        return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))


def first_output(out: Any) -> Any:
    """The prediction of a model whose further outputs are scalar losses (a mixture of experts' load balancing)."""
    return out[0] if isinstance(out, tuple) else out


RECORDS_KIND = "records"  # spec kind of a model with named inputs fed from the fields of records (``records`` program)
VALUES, TEXT, IMAGE = "values", "text", "image"  # how a record field becomes an input (spec ``inputs[].encoding``)
CLIP = "clip"  # the same for a video: a file in training, a list of base64 frames in the server
SOUND = "sound"  # a recording: its log-mel spectrogram [1, mels, frames] or waveform [1, length], in [-1, 1]
NODES, EDGES, NODE_MASK = "nodes", "edges", "node_mask"  # the same for the parts of a graph (network) record
NODE_LEVEL = "node"  # spec ``level`` of a model that answers for every node of a graph


def _edge_matrix(value: Any, nodes: int, where: str) -> np.ndarray:
    """A list of ``[u, v]`` links as a symmetric ``[N, N]`` matrix of 0 and 1, without links from a node to itself."""
    try:
        links = np.asarray(value, dtype=np.int64).reshape(-1, 2)
    except (TypeError, ValueError) as exc:
        raise GraphInputError(f"{where} must be a list of [node, node] links: {exc}") from exc
    if len(links) and not (0 <= links.min() and links.max() < nodes):
        raise GraphInputError(f"{where} links node {int(links.max())}; this input takes nodes 0 to {nodes - 1}")
    out = np.zeros((nodes, nodes), dtype=np.float32)
    out[links[:, 0], links[:, 1]] = out[links[:, 1], links[:, 0]] = 1
    np.fill_diagonal(out, 0)
    return out


def _padded_rows(value: Any, shape: list[int], where: str) -> np.ndarray:
    """One row per node, padded with zeros to ``shape`` (``[N, F]``)."""
    out = np.zeros(shape, dtype=np.float32)
    try:
        rows = np.asarray(value, dtype=np.float32).reshape(len(value), shape[1])
    except (TypeError, ValueError) as exc:
        raise GraphInputError(f"{where} must hold {shape[1]} numbers for every node: {exc}") from exc
    if len(rows) > shape[0]:
        raise GraphInputError(f"{where} has {len(rows)} nodes; this input takes at most {shape[0]}")
    out[: len(rows)] = rows
    return out


def check_links(records: Sequence[dict[str, Any]], inputs: Sequence[dict[str, Any]]) -> None:
    """Refuse a link to a node that its record does not have (it would point at padding)."""
    links = next((i["field"] for i in inputs if i.get("encoding") == EDGES), None)
    rows = next((i["field"] for i in inputs if i.get("encoding") in (NODES, NODE_MASK)), None)
    if links is None or rows is None:
        return
    for n, record in enumerate(records, 1):
        last = max((int(node) for link in record.get(links) or [] for node in link), default=-1)
        if last >= len(record.get(rows) or []):
            raise GraphInputError(f"Record {n}, field '{links}' links node {last}, which '{rows}' does not have")


def field_array(values: Sequence[Any], inp: dict[str, Any], codec: Any = None, open_image: Any = None) -> np.ndarray:
    """One graph input for a batch of record field values, as ``inp`` (a ``spec.inputs`` entry) says.

    ``values``: numbers or nested lists reshaped to ``inp["shape"]``. ``text``: strings encoded with ``codec``
    (``encode(text) -> ids``), truncated and padded on the right to ``inp["shape"][0]``. ``image``: what
    ``open_image`` turns into a PIL image (a file name in training, a base64 string in the server), resized to
    ``[C, H, W]`` and scaled to ``[0, 1]``. ``clip``: the frames ``open_image(value, T)`` gives. ``sound``: the array ``open_image(value, sound=shape)`` gives. Of a graph: ``nodes`` (a row of numbers per node) and ``edges``
    (``[u, v]`` links, as a symmetric matrix), padded to the input's size, and ``node_mask`` (1 for every node the
    record's rows have)."""
    name, field_name, shape = inp["name"], inp.get("field", inp["name"]), [int(v) for v in inp["shape"]]
    dtype = np.int64 if inp.get("dtype") == "int64" else np.float32
    out = np.zeros((len(values), *shape), dtype=dtype)
    for i, value in enumerate(values):
        where = f"Record {i + 1}, field '{field_name}' (input '{name}')"
        if value is None:
            raise GraphInputError(f"{where} is missing")
        if inp.get("encoding") == TEXT:
            ids = codec.encode(str(value))[: shape[0]]
            out[i] = int(inp.get("pad_id") or 0)
            out[i, : len(ids)] = ids
        elif inp.get("encoding") == IMAGE:
            if open_image is None:
                raise GraphInputError(f"{where} is an image, which this caller cannot open")
            out[i] = image_array(open_image(value), shape)
        elif inp.get("encoding") == CLIP:
            if open_image is None:
                raise GraphInputError(f"{where} is a video, which this caller cannot open")
            if not (clip := open_image(value, shape[1])):
                raise GraphInputError(f"{where} has no frames")
            out[i] = clip_array(clip, shape)
        elif inp.get("encoding") == SOUND:
            if open_image is None:
                raise GraphInputError(f"{where} is a recording, which this caller cannot open")
            out[i] = open_image(value, sound=shape)
        elif inp.get("encoding") == EDGES:
            out[i] = _edge_matrix(value, shape[0], where)
        elif inp.get("encoding") == NODES:
            out[i] = _padded_rows(value, shape, where)
        elif inp.get("encoding") == NODE_MASK:
            if not isinstance(value, list) or len(value) > shape[0]:
                raise GraphInputError(f"{where} must be a list with a row for each node, at most {shape[0]}")
            out[i, : len(value)] = 1
        else:
            try:
                arr = np.asarray(value, dtype=dtype)
                out[i] = arr.reshape(shape)
            except (TypeError, ValueError) as exc:
                raise GraphInputError(f"{where} does not fit the input's shape {shape}: {exc}") from exc
    return out


SEQ2SEQ_KIND = "seq2seq"  # spec kind of an encoder-decoder graph: its sources and the decoder ids in, logits out
IGNORE_LABEL = -100  # label of positions the loss skips (padding)
CTC = "ctc"  # spec ``decoding`` of a graph without a decoder: a guess for every moment, or a blank (``blank_id``)


def source_inputs(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The sources of an encoder-decoder graph as ``field_array`` entries. A model saved before graphs could read
    pictures or several sources has one text source, described by ``source_input`` and ``source_length``."""
    if spec.get("inputs"):
        return list(spec["inputs"])
    name = str(spec.get("source_input") or "source")
    entry = {"name": name, "field": str(spec.get("source_field") or "source"), "dtype": "int64", "encoding": TEXT}
    return [{**entry, "shape": [int(spec["source_length"])], "pad_id": int(spec["pad_id"])}]


def source_arrays(
    codec: Any, records: Sequence[dict[str, Any]], spec: dict[str, Any], open_image: Any = None
) -> list[np.ndarray]:
    """One array per source of an encoder-decoder graph, read from the records' fields as in training."""
    return [field_array([r.get(i["field"]) for r in records], i, codec, open_image) for i in source_inputs(spec)]


def target_arrays(codec: Any, targets: Sequence[str], spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The decoder input ``[N, T]`` (the target shifted right behind the start token) and the labels ``[N, T]`` (the
    target and end of text; padding ``IGNORE_LABEL``), as training encodes them. ``spec`` holds ``target_length``,
    ``start_id``, ``eos_id`` and ``pad_id``. With ``decoding`` ``ctc`` there is no decoder input and no end of text."""
    t_len = int(spec["target_length"])
    if spec.get("decoding") == CTC:
        labels = np.full((len(targets), t_len), IGNORE_LABEL, dtype=np.int64)
        for i, text in enumerate(targets):
            ids = codec.encode(str(text))[:t_len]
            labels[i, : len(ids)] = ids
        return np.zeros((len(targets), 0), dtype=np.int64), labels
    pad, start, eos = int(spec["pad_id"]), int(spec["start_id"]), int(spec["eos_id"])
    dec = np.full((len(targets), t_len), pad, dtype=np.int64)
    labels = np.full((len(targets), t_len), IGNORE_LABEL, dtype=np.int64)
    for i, text in enumerate(targets):
        seq = [*codec.encode(str(text)), eos][:t_len]
        shifted = [start, *seq][:t_len]
        dec[i, : len(shifted)] = shifted
        labels[i, : len(seq)] = seq
    return dec, labels


class EncodeOnce:
    """While active, each named layer (``spec.encoder_modules``: layers fed by the source alone) runs once and
    returns its first result afterwards, so decoding token by token encodes the source only once."""

    def __init__(self, model: Any, names: Sequence[str]) -> None:
        self.model, self.names = model, [n for n in names if hasattr(model, n)]
        self.cache: dict[str, Any] = {}

    def __enter__(self) -> EncodeOnce:
        for name in self.names:
            layer = getattr(self.model, name)
            original = layer.forward

            def cached(*args: Any, _name: str = name, _original: Any = original, **kwargs: Any) -> Any:
                if _name not in self.cache:
                    self.cache[_name] = _original(*args, **kwargs)
                return self.cache[_name]

            layer.forward = cached
        return self

    def __exit__(self, *exc: object) -> None:
        for name in self.names:
            vars(getattr(self.model, name)).pop("forward", None)
        self.cache.clear()


def greedy_decode(
    model: Any, sources: Sequence[Any], spec: dict[str, Any], max_new_tokens: int | None = None
) -> list[list[int]]:
    """Greedy decoding of an encoder-decoder graph for its source tensors: the decoder input grows one token at a time from the start
    token (padded to ``target_length`` when the graph takes a fixed length), until end of text or the length. The
    encoder layers run once (``EncodeOnce``)."""
    import torch

    if spec.get("decoding") == CTC:
        return _ctc_decode(model, sources, spec, max_new_tokens)
    t_len = int(spec["target_length"])
    steps = min(t_len, max_new_tokens or t_len)
    pad, start, eos = int(spec["pad_id"]), int(spec["start_id"]), int(spec["eos_id"])
    batch = sources[0].shape[0]
    dec = torch.full((batch, t_len), pad, dtype=torch.long, device=sources[0].device)
    dec[:, 0] = start
    out: list[list[int]] = [[] for _ in range(batch)]
    done = torch.zeros(batch, dtype=torch.bool)
    with torch.no_grad(), EncodeOnce(model, spec.get("encoder_modules") or []):
        for i in range(steps):
            inputs = dec if spec.get("fixed_target_length") else dec[:, : i + 1]
            nxt = first_output(model(*sources, inputs))[:, i].argmax(-1).cpu()
            for b in range(batch):
                if not done[b]:
                    if int(nxt[b]) == eos:
                        done[b] = True
                    else:
                        out[b].append(int(nxt[b]))
            if bool(done.all()):
                break
            if i + 1 < t_len:
                dec[:, i + 1] = nxt.to(dec.device)
    return out


def _ctc_decode(
    model: Any, sources: Sequence[Any], spec: dict[str, Any], max_new_tokens: int | None = None
) -> list[list[int]]:
    """The likeliest token of every moment, with repeats joined and blanks left out."""
    import torch

    with torch.no_grad():
        best = first_output(model(*sources)).argmax(-1).cpu()
    rows = [torch.unique_consecutive(row).tolist() for row in best]
    return [[i for i in row if i != int(spec["blank_id"])][:max_new_tokens] for row in rows]


def _example_fields(inputs: Sequence[dict[str, Any]], batch: int) -> tuple[Any, ...]:
    """Zeros for each ``field_array`` entry."""
    import torch

    kinds = {True: torch.long, False: torch.float}
    return tuple(
        torch.zeros(batch, *[int(v) for v in i["shape"]], dtype=kinds[i.get("dtype") == "int64"]) for i in inputs
    )


@dataclass
class GraphModel:
    model: Any
    spec: dict[str, Any]
    info: dict[str, Any] = field(default_factory=dict)
    directory: Path = Path()
    device: str = "cpu"
    _codec: TextCodec | None = field(default=None, repr=False)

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
        if self.kind in LM_KINDS:
            return torch.zeros(batch, int(self.spec["block_size"]), dtype=torch.long)
        if self.kind == SEQ2SEQ_KIND and self.spec.get("decoding") == CTC:
            return _example_fields(source_inputs(self.spec), batch)
        if self.kind == SEQ2SEQ_KIND:
            target = torch.zeros(batch, int(self.spec["target_length"]), dtype=torch.long)
            return (*_example_fields(source_inputs(self.spec), batch), target)
        if self.kind == RECORDS_KIND:  # one tensor per named input, in the graph's order
            return _example_fields(self.spec["inputs"], batch)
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

    @property
    def codec(self) -> TextCodec:
        """How this text or language model turns text into token ids (cached after the first use)."""
        if self._codec is None:
            saved = (self.spec.get("text") or {}).get("tokenizer") or self.spec.get("tokenizer") or BYTES
            self._codec = TextCodec(self.directory, str(saved))
        return self._codec

    def text_array(self, texts: Sequence[str]) -> np.ndarray:
        """Texts as ``[N, T]`` token ids, encoded, truncated and padded on the right as in training."""
        if self.kind != TEXT_KIND:
            raise GraphInputError("This model does not take text")
        length, pad = int(self.spec["text"]["length"]), int(self.spec["text"].get("pad_id") or 0)
        out = np.full((len(texts), length), pad, dtype=np.int64)
        for i, text in enumerate(texts):
            ids = self.codec.encode(str(text))[:length]
            out[i, : len(ids)] = ids
        return out

    def generate(
        self, prompt: str, max_new_tokens: int = 40, temperature: float = 1.0, top_k: int = 0, seed: int | None = None
    ) -> dict[str, Any]:
        """Continue ``prompt`` with a causal graph language model: greedy at temperature 0, else sampling from the
        softmax at ``temperature`` over the ``top_k`` likeliest tokens (0 = all). The model sees the last
        ``block_size`` tokens; generation stops at end of text."""
        import torch

        if self.kind != "language_model":
            raise GraphInputError("Only a causal language model (language_modeling) generates text")
        block, eos = int(self.spec["block_size"]), self.spec.get("eos_id")
        ids = self.codec.encode(prompt) or ([int(eos)] if eos is not None else [0])
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        new: list[int] = []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                context = torch.tensor([(ids + new)[-block:]], dtype=torch.long, device=self.device)
                logits = first_output(self.model(context))[0, -1].float().cpu()
                if temperature <= 0:
                    token = int(logits.argmax())
                else:
                    logits = logits / temperature
                    if 0 < top_k < logits.shape[-1]:
                        cutoff = logits.topk(top_k).values[-1]
                        logits = logits.masked_fill(logits < cutoff, float("-inf"))
                    token = int(torch.multinomial(logits.softmax(-1), 1, generator=generator))
                if eos is not None and token == int(eos):
                    break
                new.append(token)
        completion = self.codec.decode(new)
        return {"prompt": prompt, "completion": completion, "text": prompt + completion, "tokens": len(new)}

    def record_arrays(self, records: Sequence[dict[str, Any]], open_image: Any = None) -> list[np.ndarray]:
        """Records (dicts keyed by field) as one array per graph input, encoded as in training."""
        if self.kind != RECORDS_KIND:
            raise GraphInputError("This model does not take records of named inputs")
        arrays = []
        for inp in self.spec["inputs"]:
            field_name = inp.get("field", inp["name"])
            arrays.append(field_array([r.get(field_name) for r in records], inp, self.codec, open_image))
        check_links(records, self.spec["inputs"])
        return arrays

    def forward_inputs(self, arrays: Sequence[np.ndarray], batch_size: int = 256) -> Any:
        """The first output for several input arrays (one per graph input, same length)."""
        import torch

        outs = []
        with torch.no_grad():
            for start in range(0, len(arrays[0]) if arrays else 0, batch_size):
                chunk = [torch.from_numpy(a[start : start + batch_size]).to(self.device) for a in arrays]
                outs.append(first_output(self.model(*chunk)).float().cpu())
        return torch.cat(outs) if outs else torch.empty(0)

    def predict_records(
        self, records: Sequence[dict[str, Any]], top_k: int = 3, open_image: Any = None
    ) -> list[dict[str, Any]]:
        out = self.forward_inputs(self.record_arrays(records, open_image))
        if self.spec.get("level") != NODE_LEVEL:
            return self.predictions(out, top_k)
        return [{"nodes": self.predictions(o[:n], top_k)} for o, n in zip(out, self.node_counts(records), strict=True)]

    def node_counts(self, records: Sequence[dict[str, Any]]) -> list[int]:
        """How many nodes each record's graph has (a model that answers per node)."""
        rows = next(i["field"] for i in self.spec["inputs"] if i["encoding"] in (NODES, NODE_MASK))
        return [len(r[rows]) for r in records]

    @property
    def text_source(self) -> dict[str, Any] | None:
        """The source of an encoder-decoder graph that reads one text and nothing else."""
        inputs = source_inputs(self.spec) if self.kind == SEQ2SEQ_KIND else []
        return inputs[0] if len(inputs) == 1 and inputs[0]["encoding"] == TEXT else None

    def translate(self, sources: Sequence[str], max_new_tokens: int | None = None) -> list[dict[str, Any]]:
        """Greedy outputs of an encoder-decoder graph for source texts (the source encoded once per text)."""
        if (source := self.text_source) is None:
            raise GraphInputError("Only an encoder-decoder model (seq2seq) with one text source translates texts")
        found = self.answer([{source["field"]: text} for text in sources], max_new_tokens=max_new_tokens)
        return [{"source": text, **out} for text, out in zip(sources, found, strict=True)]

    def answer(
        self, records: Sequence[dict[str, Any]], open_image: Any = None, max_new_tokens: int | None = None
    ) -> list[dict[str, Any]]:
        """Greedy outputs of an encoder-decoder graph for records that hold each source under its field."""
        import torch

        if self.kind != SEQ2SEQ_KIND:
            raise GraphInputError("Only an encoder-decoder model (seq2seq) answers records")
        arrays = source_arrays(self.codec, records, self.spec, open_image)
        sources = [torch.from_numpy(a).to(self.device) for a in arrays]
        decoded = greedy_decode(self.model, sources, self.spec, max_new_tokens)
        return [{"output": self.codec.decode(ids), "tokens": len(ids)} for ids in decoded]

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
            out[i] = clip_array(clip, (channels, frames, height, width))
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
                outs.append(first_output(self.model(chunk)).float().cpu())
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
            raise GraphInputError("This model was exported to ONNX; running it needs onnxruntime (the ONNX plugin, on the Plugins screen)") from exc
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
        from backend.core.engines.ml.runtime import estimator_runtime  # in-platform only: images use served_estimator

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
    args = x if isinstance(x, tuple) else (x,)  # a records model takes one tensor per input
    with torch.no_grad():
        gm.model(*args)
        t = time.perf_counter()
        for _ in range(runs):
            gm.model(*args)
    return round(1000 * (time.perf_counter() - t) / runs, 3)
