"""A run assembled from components (D29 §5): a source, what preprocesses its examples, a model, a loss and metrics,
trained on the generic loop. Nothing here knows what kind of data or model it is.

The saved folder holds ``model.safetensors`` and ``pipeline.json``: which components made it, with their options and
what they learnt, and the types of the values that went in, so that evaluation and serving can rebuild the same run.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from backend.core.engines.ml import components
from backend.core.engines.ml.modalities.data import split_seed
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.parts import Part
from backend.core.engines.ml.runtime.values import ValueType, batch
from backend.core.engines.ml.training import parallel, stream
from backend.core.engines.ml.training.loop_parts import DatasetSource, Source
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

SHUFFLE_BUFFER = 10_000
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
    shuffle_buffer: int = SHUFFLE_BUFFER  # examples a streamed source is shuffled among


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
    for made in batched(examples, batch_size):
        chunk = list(made)
        values = _apply(parts, model, collate(chunk, types), device)
        numbers = {"loss": float(_read(parts.loss, values))}
        for metric in parts.metrics:
            numbers.update(_read(metric, values))
        for name, value in numbers.items():
            totals[name] = totals.get(name, 0.0) + value * len(chunk)
        rows += len(chunk)
        if report:
            report(rows)
    if not rows:
        raise ProgramError("There are no examples to score")
    return {name: value / rows for name, value in totals.items()}


def prepare(example: Mapping[str, Any], preprocess: list[Any]) -> dict[str, Any]:
    """An example with every preprocessing applied."""
    out = dict(example)
    for part in preprocess:
        out.update(part(out))
    return out


class Prepared(torch.utils.data.Dataset[dict[str, Any]]):
    """The source's examples with every preprocessing applied, one at a time as they are asked for."""

    def __init__(self, examples: Any, preprocess: list[Any]) -> None:
        self.examples, self.preprocess = examples, preprocess

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return prepare(self.examples[index], self.preprocess)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return (self[i] for i in range(len(self)))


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
        train, validation = self._examples(params, seed)
        # Each preprocessing learns from the examples as the ones before it leave them.
        for i, part in enumerate(parts.preprocess):
            if getattr(type(part), "fit", Part.fit) is not Part.fit:
                part.fit(self._prepared(train, parts.preprocess[:i]))
        problems = components.check(
            parts.source, parts.preprocess, parts.model, parts.loss, parts.metrics, parts.decode
        )
        if problems:
            raise ProgramError("These components do not fit together: " + "; ".join(problems))
        self.types: dict[str, ValueType] = dict(parts.source.gives)
        for part in parts.preprocess:
            self.types.update(part.gives)
        getattr(parts.model, "size", Part.size.__get__(parts.model))(self.types)
        model = parts.model.build()
        return ProgramSetup(
            model,
            self._prepared(train, parts.preprocess),
            None if validation is None else self._prepared(validation, parts.preprocess),
        )

    def _examples(self, params: ProgramParams, seed: int) -> tuple[Any, Any]:
        """The training and validation examples: lists from a source that gives them, splits of a streamed one."""
        source = self.parts.source
        if stream.is_streamed(source):
            shards = list(source.shards(params.dataset_path))
            self.counts, held = stream.count(source, shards, seed, params.validation_split)
            total = sum(self.counts)
            train: Any = stream.Split(source, shards, seed, params.validation_split)
            validation: Any = stream.Split(source, shards, seed, params.validation_split, validation=True)
        else:
            train, validation = source.examples(params.dataset_path, params.validation_split, seed)
            total, held = len(train), len(validation)
        if not total:
            raise ProgramError(f"The source gave no training examples from {params.dataset_path}")
        return train, validation if held else None

    def _prepared(self, examples: Any, preprocess: list[Any]) -> Any:
        if isinstance(examples, stream.Split):
            return stream.Mapped(examples, partial(prepare, preprocess=preprocess))
        return Prepared(examples, preprocess)

    def data_source(self, setup: ProgramSetup, ctx: ProgramContext) -> Source:
        params = ctx.params
        par = parallel.Parallel(params.distributed)
        joined = partial(collate, types=self.types)
        if isinstance(setup.train_set, stream.Mapped):
            return stream.StreamSource(
                cast("stream.Split", setup.train_set.examples),
                self.counts,
                setup.train_set.prepare,
                joined,
                batch_size=params.batch_size,
                buffer=self.assembly.shuffle_buffer,
                accumulation=params.gradient_accumulation_steps,
                rank=par.rank,
                world_size=par.world_size,
            )
        return DatasetSource(
            setup.train_set, params.batch_size, params.seed,
            par.sampler(setup.train_set, params.seed), collate=joined,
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
