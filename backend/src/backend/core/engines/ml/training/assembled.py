"""A run assembled from components (D29 §5): a source, what preprocesses its examples, a model, a loss and metrics,
trained on the generic loop. Nothing here knows what kind of data or model it is.

The saved folder holds ``model.safetensors`` and ``pipeline.json``: which components made it, with their options and
what they learnt, and the types of the values that went in, so that evaluation and serving can rebuild the same run.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from backend.core.engines.ml import components
from backend.core.engines.ml.modalities.data import split_seed
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.values import ValueType, batch
from backend.core.engines.ml.training import parallel
from backend.core.engines.ml.training.loop_parts import DatasetSource
from backend.core.engines.ml.training.programs import (
    EVAL_BATCH,
    ProgramContext,
    ProgramError,
    ProgramParams,
    ProgramSetup,
    train_with_loop,
)

if TYPE_CHECKING:
    from torch import nn

logger = logging.getLogger(__name__)

PIPELINE_FILE = "pipeline.json"
WEIGHTS_FILE = "model.safetensors"


@dataclass
class Choice:
    """One chosen component."""

    name: str
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class Assembly:
    source: Choice
    model: Choice
    loss: Choice
    preprocess: list[Choice] = field(default_factory=list)
    metrics: list[Choice] = field(default_factory=list)
    decode: Choice | None = None  # how the server answers


@dataclass
class Parts:
    source: Any
    preprocess: list[Any]
    model: Any
    loss: Any
    metrics: list[Any]
    decode: Any = None


def build_parts(assembly: Assembly) -> Parts:
    return Parts(
        components.build(assembly.source.name, "source", assembly.source.options),
        [components.build(c.name, "preprocess", c.options) for c in assembly.preprocess],
        components.build(assembly.model.name, "model", assembly.model.options),
        components.build(assembly.loss.name, "loss", assembly.loss.options),
        [components.build(c.name, "metric", c.options) for c in assembly.metrics],
        components.build(assembly.decode.name, "decode", assembly.decode.options) if assembly.decode else None,
    )


def collate(examples: list[dict[str, Any]], types: Mapping[str, ValueType]) -> dict[str, Any]:
    return batch([{name: example[name] for name in types} for example in examples], types)


def _read(part: Any, values: Mapping[str, Any]) -> Any:
    """``part`` called with the values it takes, and their padding masks."""
    named = {name: values[name] for name in part.takes if name in values}
    named.update({f"{name}_mask": values[f"{name}_mask"] for name in part.takes if f"{name}_mask" in values})
    return part(**named)


def _apply(parts: Parts, model: nn.Module, given: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """The batch's values with the model's added."""
    values = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in given.items()}
    takes = parts.model.takes
    inputs = {name: values[name] for name in takes if name in values}
    inputs.update({f"{name}_mask": values[f"{name}_mask"] for name in takes if f"{name}_mask" in values})
    values.update(model(**inputs))
    return values


def score(
    parts: Parts,
    model: nn.Module,
    examples: Any,
    types: Mapping[str, ValueType],
    device: torch.device,
    batch_size: int = EVAL_BATCH,
    report: Callable[[int], None] | None = None,
) -> dict[str, float]:
    """The loss and the metrics over prepared examples: the validation of a training run and the evaluation of a saved
    model both come from here, so the two agree. Each number is the mean over the examples."""
    totals: dict[str, float] = {}
    rows = 0
    for start in range(0, len(examples), batch_size):
        chunk = [examples[i] for i in range(start, min(start + batch_size, len(examples)))]
        values = _apply(parts, model, collate(chunk, types), device)
        numbers = {"loss": float(_read(parts.loss, values))}
        for metric in parts.metrics:
            numbers.update(_read(metric, values))
        for name, value in numbers.items():
            totals[name] = totals.get(name, 0.0) + value * len(chunk)
        rows += len(chunk)
        if report:
            report(rows)
    return {name: value / rows for name, value in totals.items()}


class Prepared(torch.utils.data.Dataset[dict[str, Any]]):
    """The source's examples with every preprocessing applied, one at a time as they are asked for."""

    def __init__(self, examples: Any, preprocess: list[Any]) -> None:
        self.examples, self.preprocess = examples, preprocess

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = dict(self.examples[index])
        for part in self.preprocess:
            example.update(part(example))
        return example


def request_fields(parts: Parts) -> list[str]:
    """The source's values a request has to carry: what the model takes, followed back through the preprocessing."""
    need = set(parts.model.takes)
    for part in reversed(parts.preprocess):
        if given := need & set(part.gives):
            need = (need - given) | set(part.takes)
    return [name for name in parts.source.gives if name in need]


class AssembledProgram:
    def __init__(self, assembly: Assembly) -> None:
        self.assembly = assembly

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        params = ctx.params
        self.parts = parts = build_parts(self.assembly)
        ctx.hooks.report(3, "Loading examples", {})
        seed = split_seed(params.data_seed, params.seed)
        train, validation = parts.source.examples(params.dataset_path, params.validation_split, seed)
        if not len(train):
            raise ProgramError(f"The source gave no training examples from {params.dataset_path}")
        # Each preprocessing learns from the examples as the ones before it leave them.
        for i, part in enumerate(parts.preprocess):
            part.fit(Prepared(train, parts.preprocess[:i]))
        problems = components.check(
            parts.source, parts.preprocess, parts.model, parts.loss, parts.metrics, parts.decode
        )
        if problems:
            raise ProgramError("These components do not fit together: " + "; ".join(problems))
        self.types: dict[str, ValueType] = dict(parts.source.gives)
        for part in parts.preprocess:
            self.types.update(part.gives)
        model = parts.model.build()
        return ProgramSetup(
            model,
            Prepared(train, parts.preprocess),
            Prepared(validation, parts.preprocess) if len(validation) else None,
        )

    def data_source(self, setup: ProgramSetup, ctx: ProgramContext) -> DatasetSource:
        par = parallel.Parallel(ctx.params.distributed)
        return DatasetSource(
            setup.train_set, ctx.params.batch_size, ctx.params.seed,
            par.sampler(setup.train_set, ctx.params.seed), collate=partial(collate, types=self.types),
        )

    def step(self, model: nn.Module, given: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        return _read(self.parts.loss, _apply(self.parts, model, given, ctx.device)), {}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        return score(self.parts, model, val_set, self.types, ctx.device)

    def state_dict(self) -> dict[str, Any]:
        return {"preprocess": [part.state_dict() for part in self.parts.preprocess]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # A resumed run reads new values with what the first one learnt, not with what it would learn now.
        for part, learnt in zip(self.parts.preprocess, state.get("preprocess") or [], strict=False):
            part.load_state_dict(learnt)

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        from safetensors.torch import save_file

        save_file({k: v.detach().cpu().contiguous().clone() for k, v in weights.items()}, str(out_dir / WEIGHTS_FILE))
        parts, chosen = self.parts, self.assembly
        described = {
            "source": {**asdict(chosen.source), "state": parts.source.state_dict()},
            "preprocess": [
                {**asdict(c), "state": part.state_dict()}
                for c, part in zip(chosen.preprocess, parts.preprocess, strict=True)
            ],
            "model": {**asdict(chosen.model), "state": parts.model.state_dict()},
            "loss": asdict(chosen.loss),
            "metrics": [asdict(c) for c in chosen.metrics],
            "types": {name: asdict(kind) for name, kind in self.types.items()},
            "inputs": {name: asdict(kind) for name, kind in parts.source.gives.items()},
            "request": request_fields(parts),
        }
        if chosen.decode:
            described["decode"] = {**asdict(chosen.decode), "state": parts.decode.state_dict()}
        (out_dir / PIPELINE_FILE).write_text(json.dumps(described, indent=2), encoding="utf-8")
        return {"components": described}


def train_assembled(assembly: Assembly, params: ProgramParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Train the assembly; across processes when ``params.distributed`` asks for it."""
    return parallel.start(_train, (assembly, params), params.distributed, hooks or RunHooks())


def _train(run: tuple[Assembly, ProgramParams], hooks: RunHooks) -> dict[str, Any]:
    """Module-level so spawned ranks can import it."""
    assembly, params = run
    return train_with_loop(AssembledProgram(assembly), params, hooks)
