"""Predict with a model assembled from components (D29 §6): read its folder, run preprocess, model and decode over
the records of a request.

Copied into the model server's image together with ``parts`` and ``values``, so it imports nothing from ``backend``.
The component classes are handed in by the caller: what the model's own folder says is never imported.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .values import ARRAY, IDS, LINKS, MASK, ValueType, batch

_ROW_PER_RECORD = 2  # scores of shape [records, classes]

PIPELINE_FILE = "pipeline.json"
WEIGHTS_FILE = "model.safetensors"

_DTYPES = {ARRAY: torch.float32, IDS: torch.long, LINKS: torch.long, MASK: torch.bool}


class RequestError(ValueError):
    """A record that does not carry what the model reads."""


def _convert(value: Any, kind: ValueType, name: str) -> Any:
    """A JSON value as the value the source would give; raw values (text, an encoded picture) stay as they are."""
    if kind.kind not in _DTYPES:
        return value
    try:
        tensor = torch.tensor(value, dtype=_DTYPES[kind.kind])
    except (TypeError, ValueError, RuntimeError) as exc:
        raise RequestError(f"{name}: not numbers of one shape ({exc})") from exc
    if kind.axes:
        wanted = kind.sizes or (None,) * len(kind.axes)
        if tensor.ndim != len(kind.axes) or any(
            want is not None and want != have for want, have in zip(wanted, tensor.shape, strict=False)
        ):
            shape = ", ".join(f"{axis}={size or 'any'}" for axis, size in zip(kind.axes, wanted, strict=True))
            raise RequestError(f"{name}: shape {list(tensor.shape)} given where ({shape}) is expected")
    return tensor


def _named(part: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    """The values ``part`` takes, and their padding masks."""
    out = {name: values[name] for name in part.takes if name in values}
    out.update({f"{name}_mask": values[f"{name}_mask"] for name in part.takes if f"{name}_mask" in values})
    return out


class Pipeline:
    def __init__(
        self, described: dict[str, Any], preprocess: list[Any], model: torch.nn.Module, takes: Any, decode: Any
    ) -> None:
        self.described, self.preprocess, self.model, self.takes, self.decode = (
            described,
            preprocess,
            model,
            takes,
            decode,
        )
        self.inputs = {n: ValueType.from_dict(k) for n, k in described["inputs"].items()}
        self.types = {n: ValueType.from_dict(k) for n, k in described["types"].items()}
        self.fields: list[str] = list(described["request"])
        self.classes: tuple[str, ...] = next((t.classes for t in self.types.values() if t.classes), ())
        self.device = next((p.device for p in model.parameters()), torch.device("cpu"))

    def parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _prepare(self, record: Any) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise RequestError("a record is an object keyed by field")
        values = {n: _convert(record[n], self.inputs[n], n) for n in self.fields if n in record}
        for part in self.preprocess:
            # One that reads a value a request does not carry, such as the target, is left out.
            if all(name in values or kind.optional for name, kind in part.takes.items()):
                values.update(part(values))
        if missing := [n for n, kind in self.takes.items() if n not in values and not kind.optional]:
            wanted = ", ".join(self.fields)
            raise RequestError(f"{', '.join(missing)} is missing; a record carries {wanted}")
        return values

    def predict(self, records: Sequence[Any], top_k: int = 3) -> list[Any]:
        if not records:
            return []
        prepared = []
        for i, record in enumerate(records):
            try:
                prepared.append(self._prepare(record))
            except RequestError as exc:
                raise RequestError(f"record {i + 1}: {exc}") from exc
        names = [n for n in self.takes if n in prepared[0]]
        if any([n for n in self.takes if n in p] != names for p in prepared):
            raise RequestError("every record has to carry the same fields")
        joined = batch([{n: p[n] for n in names} for p in prepared], {n: self.types[n] for n in names})
        values = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in joined.items()}
        with torch.no_grad():
            given = self.model(**{k: v for k, v in values.items() if k in names or k.removesuffix("_mask") in names})
        values.update(given)
        if self.decode is not None:
            return list(self.decode(**_named(self.decode, values)))
        return self._default_answer(given, len(records), top_k)

    def _default_answer(self, given: Mapping[str, Any], count: int, top_k: int) -> list[Any]:
        """Class probabilities when the model scores the classes it was trained on, else its values as lists."""
        scores = given.get("scores")
        if (
            self.classes
            and scores is not None
            and scores.ndim == _ROW_PER_RECORD
            and scores.shape[1] == len(self.classes)
        ):
            probabilities, chosen = scores.softmax(dim=-1).topk(min(top_k, len(self.classes)), dim=-1)
            return [
                [{"class": self.classes[c], "probability": round(p, 6)} for p, c in zip(ps, cs, strict=True)]
                for ps, cs in zip(probabilities.tolist(), chosen.tolist(), strict=True)
            ]
        return [{name: value[i].tolist() for name, value in given.items()} for i in range(count)]


def load(
    model_dir: str | Path,
    preprocess: Sequence[Callable[..., Any]],
    model: Callable[..., Any],
    decode: Callable[..., Any] | None = None,
    device: str = "cpu",
) -> Pipeline:
    """The saved model, built from the classes given and from the options and state in its folder."""
    from safetensors.torch import load_file

    folder = Path(model_dir)
    described = json.loads((folder / PIPELINE_FILE).read_text(encoding="utf-8"))

    def build(factory: Callable[..., Any], saved: Mapping[str, Any]) -> Any:
        part = factory(**(saved.get("options") or {}))
        part.load_state_dict(saved.get("state") or {})
        return part

    parts = [build(factory, saved) for factory, saved in zip(preprocess, described["preprocess"], strict=True)]
    head = build(model, described["model"])
    network = head.build()
    network.load_state_dict(load_file(str(folder / WEIGHTS_FILE)))
    network.to(device).eval()
    answer = build(decode, described["decode"]) if decode is not None else None
    return Pipeline(described, parts, network, head.takes, answer)
