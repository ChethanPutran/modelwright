"""Evaluate a model assembled from components (D29 §6): rebuild it from ``pipeline.json`` and score the dataset with the
same code that validated it during training."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

import torch

from backend.core.engines.ml import components
from backend.core.engines.ml.runtime.values import ValueType, check_connections
from backend.core.engines.ml.training import stream
from backend.core.engines.ml.training.assembled import (
    PIPELINE_FILE,
    WEIGHTS_FILE,
    Assembly,
    Choice,
    Parts,
    Prepared,
    build_parts,
    prepare,
    score,
)

TASK = "components"


def is_assembled(model_path: str | Path) -> bool:
    folder = Path(model_path)
    return (folder / PIPELINE_FILE).is_file() and (folder / WEIGHTS_FILE).is_file()


def _choice(described: dict[str, Any], may_read: Callable[[str], bool]) -> Choice:
    options = dict(described.get("options") or {})
    for name, value in options.items():
        # The file is in the model's folder, which anyone who can upload a model writes.
        if name.endswith("_path") and not may_read(str(value)):
            raise ValueError(
                f"The model's {described['name']!r} component reads {name}, outside the folders a step may read"
            )
    return Choice(str(described["name"]), options)


def _every_example(parts: Parts, dataset_path: str, most: int) -> tuple[Any, int]:
    """Every example the source gives, prepared (nothing is held back), and how many; 0 = not known before reading."""
    if stream.is_streamed(parts.source):
        split = stream.Split(parts.source, list(parts.source.shards(dataset_path)), seed=0)
        wanted = islice(split, most) if most else split
        return stream.Mapped(wanted, partial(prepare, preprocess=parts.preprocess)), 0
    examples, _ = parts.source.examples(dataset_path, 0.0, 0)
    examples = examples[:most] if most else examples
    if not len(examples):
        raise ValueError(f"The source gave no examples from {dataset_path}")
    return Prepared(examples, parts.preprocess), len(examples)


def evaluate_assembled(
    model_path: str,
    dataset_path: str,
    *,
    batch_size: int = 64,
    max_examples: int = 0,
    report: Callable[[float, str], None] = lambda p, m: None,
    may_read: Callable[[str], bool] = lambda path: True,
    device: str = "auto",
) -> dict[str, Any]:
    """The loss and the metrics the model was trained with, over the examples its source reads from ``dataset_path``."""
    from safetensors.torch import load_file

    folder = Path(model_path)
    described = json.loads((folder / PIPELINE_FILE).read_text(encoding="utf-8"))
    parts = build_parts(
        Assembly(
            source=_choice(described["source"], may_read),
            model=_choice(described["model"], may_read),
            loss=_choice(described["loss"], may_read),
            preprocess=[_choice(c, may_read) for c in described["preprocess"]],
            metrics=[_choice(c, may_read) for c in described["metrics"]],
        )
    )
    parts.source.load_state_dict(described["source"].get("state") or {})
    for part, saved in zip(parts.preprocess, described["preprocess"], strict=True):
        part.load_state_dict(saved.get("state") or {})
    parts.model.load_state_dict(described["model"].get("state") or {})
    types = {name: ValueType.from_dict(kind) for name, kind in described["types"].items()}
    # What the source gives now has to be what the model learnt from: other class names, say, would score nonsense.
    now = dict(parts.source.gives)
    for part in parts.preprocess:
        now.update(part.gives)
    if problems := check_connections(now, types):
        raise components.ComponentError(
            "The components no longer give what the model was trained on: " + "; ".join(problems)
        )

    report(10, "Loading examples")
    examples, total = _every_example(parts, dataset_path, max_examples)
    chosen = torch.device("cuda" if device != "cpu" and torch.cuda.is_available() else "cpu")
    model = parts.model.build()
    model.load_state_dict(load_file(str(folder / WEIGHTS_FILE)))
    model.to(chosen).eval()
    scored = 0

    def progress(done: int) -> None:
        nonlocal scored
        scored = done
        # A streamed source does not say how many there are.
        report(10 + 85 * done / total if total else 50, f"Scored {done}{f' of {total}' if total else ''} examples")

    with torch.no_grad():
        numbers = score(parts, model, examples, types, chosen, batch_size, report=progress)
    return {
        "task": TASK,
        "metrics": {**{k: round(v, 6) for k, v in numbers.items()}, "evaluated_samples": scored},
        "components": {"source": described["source"]["name"], "model": described["model"]["name"]},
    }
