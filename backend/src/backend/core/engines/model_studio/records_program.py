"""Training program ``records``: a graph with several named inputs (and outputs) on JSONL, JSON or CSV records (C1).

Each graph input reads one field of every record: the field named in ``input_map`` (``image:photo|question:text``, or a
dict), else the field with the input's own name. A field becomes the input's tensor by its value and the input's type:

- numbers or nested lists, reshaped to the input's shape (every dimension but the batch must be known);
- text, for an int64 input ``[B, T]``: encoded with the ``tokenizer_path`` tokenizer (else UTF-8 bytes), truncated and
  padded to ``T`` (its value, its symbol's ``max``, else its example);
- a file name, for a float input ``[B, C, H, W]``: an image under the dataset's folder, resized and scaled to [0, 1].

The target is ``target_field`` (default ``label``): classification when it holds text or a few integers (``task``
overrides), else regression. The loss: an objective graph with one input per model output and then the target, else
cross-entropy or mean squared error on the first output plus ``aux_weight`` times any further (scalar) outputs. A graph
with one input and one output trains the same way. The saved model records each input's field and encoding, so
evaluation and the server encode records exactly as here (``graph_runtime.field_array``).
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from backend.core.engines.ml.modalities.data import DataError, split_indices, split_seed
from backend.core.engines.ml.modalities.text.codec import CodecError, TokenCodec, load_codec, save_codec
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.graph_runtime import IMAGE, RECORDS_KIND, TEXT, VALUES, GraphInputError
from backend.core.engines.ml.runtime.records import CorpusError, image_opener, load_records
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL
from backend.core.engines.model_studio.trainer import OBJECTIVE_SUBMODEL, build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

DEFAULT_TARGET = "label"
DEFAULT_AUX_WEIGHT = 0.01
MAX_AUTO_CLASSES = 20  # integer targets with at most this many values are classes when task is auto
TOKEN_RANK, IMAGE_RANK = 2, 4
EVAL_BATCH = 256


class RecordsError(DataError):
    """The graph and the records do not fit together."""


def parse_input_map(value: Any) -> dict[str, str]:
    """``'image:photo|question:text'`` (or a dict) -> ``{'image': 'photo', 'question': 'text'}``."""
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    mapping: dict[str, str] = {}
    for part in (p.strip() for p in str(value or "").split("|")):
        if not part:
            continue
        name, sep, field_name = part.partition(":")
        if not sep or not name.strip() or not field_name.strip():
            raise RecordsError(f"Bad input_map entry {part!r}; write input:field, separated by |")
        mapping[name.strip()] = field_name.strip()
    return mapping


def _analysis(package: dict[str, Any]) -> Analysis:
    a = analyze(ModelPackage.model_validate(package))
    if a.errors or a.definition is None:
        first = a.errors[0].message if a.errors else "it is missing"
        raise RecordsError(f"The graph has {len(a.errors)} error(s), first: {first}; fix them in Model Studio")
    return a


def _token_length(a: Analysis, name: str) -> int:
    steps = a.types[(GRAPH_IN, name)].shape[1]
    if steps.is_number:
        return int(steps)
    length = a.env.upper_bound(steps)
    if length is None:
        length = a.env.concrete(steps)
    if length is None:
        raise RecordsError(f"Give input '{name}''s length T a value, a max or an example")
    return int(length)


def describe_inputs(
    a: Analysis,
    input_map: dict[str, str],
    sample: dict[str, Any],
    codec: TokenCodec | None,
    skip: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """The ``spec.inputs`` entries of a graph for records like ``sample``: field, dtype, shape and encoding. ``skip``
    names inputs that no field feeds."""
    d = a.definition
    assert d is not None
    names = [i.name for i in d.inputs if i.name not in skip]
    unknown = sorted(set(input_map) - set(names))
    if unknown:
        raise RecordsError(f"input_map names {', '.join(unknown)}, which the graph does not have ({', '.join(names)})")
    out = []
    for name in names:
        t = a.types[(GRAPH_IN, name)]
        field_name = input_map.get(name, name)
        if field_name not in sample:
            raise RecordsError(
                f"Graph input '{name}' reads field '{field_name}', which the records do not have; "
                f"fields: {', '.join(sorted(sample)[:12])} (map it with input_map={name}:<field>)"
            )
        value = sample[field_name]
        entry: dict[str, Any] = {
            "name": name,
            "field": field_name,
            "dtype": "int64" if t.dtype in INTEGRAL else "float32",
        }
        if t.dtype not in INTEGRAL and t.dtype not in FLOATING:
            raise RecordsError(f"Graph input '{name}' is {t.dtype}; records feed float or int64 inputs")
        if isinstance(value, str) and t.dtype in INTEGRAL and t.rank == TOKEN_RANK:
            entry.update(encoding=TEXT, shape=[_token_length(a, name)], pad_id=codec.pad_id if codec else 0)
        elif isinstance(value, str) and t.dtype in FLOATING and t.rank == IMAGE_RANK:
            entry["encoding"] = IMAGE
        elif isinstance(value, str):
            raise RecordsError(
                f"Field '{field_name}' holds text, but input '{name}' is {t.dtype} of rank {t.rank}: text needs int64 "
                "[B, T] and an image file float32 [B, C, H, W]"
            )
        else:
            entry["encoding"] = VALUES
        if "shape" not in entry:
            shape = [a.env.concrete(dim) for dim in t.shape[1:]]
            if None in shape:
                raise RecordsError(f"Give every dimension of input '{name}' but the batch a value or an example")
            entry["shape"] = shape
        out.append(entry)
    return out


def _targets(values: list[Any], task: str) -> tuple[np.ndarray, str, list[str]]:
    if any(v is None for v in values):
        raise RecordsError("Some records have no target value")
    if task == "auto":
        if any(isinstance(v, (str, bool)) for v in values):
            task = "classification"
        elif all(isinstance(v, int) for v in values) and len(set(values)) <= MAX_AUTO_CLASSES:
            task = "classification"
        else:
            task = "regression"
    if task == "classification":
        classes = sorted({str(v) for v in values})
        index = {c: i for i, c in enumerate(classes)}
        return np.asarray([index[str(v)] for v in values], dtype=np.int64), task, classes
    try:
        y = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise RecordsError(f"Regression targets must be numbers or lists of numbers: {exc}") from exc
    return (y if y.ndim > 1 else y[:, None]), task, []


class Objective:
    """A loss graph taking every model output and then the target; its first output is the loss."""

    def __init__(self, package: ModelPackage, outputs: int, task: str) -> None:
        sub = package.submodels[OBJECTIVE_SUBMODEL]
        a = analyze(package, definition=sub.definition)
        if a.errors or a.definition is None:
            first = a.errors[0].message if a.errors else "it is missing"
            raise RecordsError(f"The objective graph '{sub.definition}' has errors: {first}")
        d = a.definition
        if len(d.inputs) != outputs + 1 or not d.outputs:
            raise RecordsError(
                f"The objective graph needs {outputs + 1} inputs (the model's {outputs} output(s), then the target)"
            )
        for o in d.outputs:
            if a.types[a.output_sources[o.name].key].rank != 0:
                raise RecordsError(f"Objective output '{o.name}' must be a scalar (the loss first, then metrics)")
        target = a.types[(GRAPH_IN, d.inputs[-1].name)]
        if (target.dtype in INTEGRAL) != (task == "classification"):
            raise RecordsError(f"The objective's target input is {target.dtype}, which does not fit {task} targets")
        self.target_rank = target.rank
        self.metrics = [o.name for o in d.outputs[1:]]
        self.source = generate(a, factory="build_objective")["files"]["model.py"]
        module = types.ModuleType("mgir_objective")
        exec(compile(self.source, "<mgir:objective.py>", "exec"), module.__dict__)  # code the platform generated
        self.fn = module.build_objective()


class RecordsProgram:
    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        o, p = ctx.params.options, ctx.params
        package = ModelPackage.model_validate(p.package)
        a = _analysis(p.package)
        d = a.definition
        assert d is not None
        try:
            records = load_records(p.dataset_path)
        except (CorpusError, OSError) as exc:
            raise RecordsError(str(exc)) from exc
        if not records:
            raise RecordsError(f"No records found in {p.dataset_path}")
        self.target_field = str(o.get("target_field") or DEFAULT_TARGET)
        if self.target_field not in records[0]:
            raise RecordsError(f"The records have no target field '{self.target_field}'; set target_field")
        self.codec: TokenCodec | None = None
        tokens = any(a.types[(GRAPH_IN, i.name)].dtype in INTEGRAL for i in d.inputs)
        try:
            self.codec = load_codec(str(o.get("tokenizer_path") or "")) if tokens else None
        except CodecError as exc:
            raise RecordsError(str(exc)) from exc
        self.inputs = describe_inputs(a, parse_input_map(o.get("input_map")), records[0], self.codec)
        opener = image_opener(p.dataset_path)
        try:
            arrays = [
                graph_runtime.field_array([r.get(i["field"]) for r in records], i, self.codec, opener)
                for i in self.inputs
            ]
        except (GraphInputError, CorpusError) as exc:
            raise RecordsError(str(exc)) from exc
        y, self.task, self.classes = _targets([r.get(self.target_field) for r in records], str(o.get("task", "auto")))
        self.outputs = [out.name for out in d.outputs]
        has_objective = OBJECTIVE_SUBMODEL in package.submodels
        self._check_outputs(a, y, has_objective)
        self.objective = Objective(package, len(self.outputs), self.task) if has_objective else None
        self.aux_weight = float(o.get("aux_weight", DEFAULT_AUX_WEIGHT))
        self.rows = len(records)
        val_idx, train_idx = split_indices(len(records), p.validation_split, split_seed(p.data_seed, p.seed), None)
        tensors = [torch.from_numpy(arr) for arr in [*arrays, y]]
        module, self.source = build_module(a)
        train = torch.utils.data.TensorDataset(*[t[train_idx] for t in tensors])
        val = torch.utils.data.TensorDataset(*[t[val_idx] for t in tensors]) if len(val_idx) else None
        return ProgramSetup(module.build_model(), train, val)

    def _check_outputs(self, a: Analysis, y: np.ndarray, has_objective: bool) -> None:
        first = a.types[a.output_sources[self.outputs[0]].key]
        last = a.env.concrete(first.shape[-1]) if first.rank else 1
        if self.task == "classification" and last is not None and last != len(self.classes):
            raise RecordsError(
                f"Output '{self.outputs[0]}' gives {last} scores but the target has {len(self.classes)} classes; "
                f"set its size to {len(self.classes)}"
            )
        if self.task == "regression" and last is not None and last != y.shape[1]:
            raise RecordsError(
                f"Output '{self.outputs[0]}' gives {last} values per record; the target has {y.shape[1]}"
            )
        if has_objective:  # the objective graph decides what the further outputs mean
            return
        for name in self.outputs[1:]:
            if a.types[a.output_sources[name].key].rank != 0:
                raise RecordsError(f"Output '{name}' must be a scalar loss, or add an objective graph that uses it")

    def _loss(self, outs: list[torch.Tensor], target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.objective is not None:
            t = target if self.task == "classification" else target.float()
            while t.dim() > self.objective.target_rank and t.shape[-1] == 1:
                t = t.squeeze(-1)
            res = self.objective.fn(*outs, t)
            if not self.objective.metrics:
                return res, {}
            return res[0], dict(zip(self.objective.metrics, res[1:], strict=True))
        pred = outs[0]
        if self.task == "classification":
            loss = nn.functional.cross_entropy(pred, target)
        else:
            loss = nn.functional.mse_loss(pred.reshape(target.shape), target)
        for extra in outs[1:]:
            loss = loss + self.aux_weight * extra
        return loss, {}

    @staticmethod
    def _outputs(model: nn.Module, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        out = model(*inputs)
        return list(out) if isinstance(out, tuple) else [out]

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        *inputs, target = (t.to(ctx.device) for t in batch)
        if self.objective is not None:
            self.objective.fn.to(ctx.device)
        loss, metrics = self._loss(self._outputs(model, inputs), target)
        return loss, {k: float(v) for k, v in metrics.items()}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        totals: dict[str, float] = {}
        correct, squared, count = 0.0, 0.0, 0
        tensors = val_set.tensors
        with torch.no_grad():
            for start in range(0, len(tensors[0]), EVAL_BATCH):
                *inputs, target = (t[start : start + EVAL_BATCH].to(ctx.device) for t in tensors)
                outs = self._outputs(model, inputs)
                loss, metrics = self._loss(outs, target)
                n = len(target)
                for name, value in {"loss": loss, **metrics}.items():
                    totals[name] = totals.get(name, 0.0) + float(value) * n
                if self.task == "classification":
                    correct += float((outs[0].argmax(-1) == target).sum())
                else:
                    squared += float(((outs[0].reshape(target.shape) - target) ** 2).mean(-1).sum())
                count += n
        result = {k: v / max(count, 1) for k, v in totals.items()}
        if self.task == "classification":
            result["accuracy"] = correct / max(count, 1)
        else:
            result["rmse"] = (squared / max(count, 1)) ** 0.5
        return result

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in weights.items()}, str(out_dir / graph_runtime.WEIGHTS_FILE))
        (out_dir / graph_runtime.MODEL_FILE).write_text(self.source)
        package = ModelPackage.model_validate(ctx.params.package)
        (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2))
        if self.objective is not None:
            (out_dir / "objective.py").write_text(self.objective.source)
        tokenizer = save_codec(self.codec, out_dir) if self.codec is not None else None
        spec = {
            "kind": RECORDS_KIND,
            "task": self.task,
            "classes": self.classes,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "target_field": self.target_field,
            "tokenizer": tokenizer,
        }
        (out_dir / graph_runtime.SPEC_FILE).write_text(json.dumps(spec, indent=2))
        return {
            "data_kind": RECORDS_KIND,
            "task": self.task,
            "classes": self.classes,
            "inputs": {i["name"]: f"{i['field']} ({i['encoding']})" for i in self.inputs},
            "dataset_path": str(Path(ctx.params.dataset_path).resolve()),
            "dataset_rows": self.rows,
            "validation_split": ctx.params.validation_split,
        }
