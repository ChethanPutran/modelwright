"""Record a model's dataflow by running it once on the meta device (no weights, no memory, no arithmetic).

``torch.fx`` cannot trace most Hugging Face models (their forward branches on Python values), so the model is run on
meta tensors instead, with two recorders:

- forward hooks on the *units*: modules that become one node (a library layer with a component, or a module kept
  whole as an external node: one whose class name says attention, or one that owns weights directly, or a leaf with
  no component). Calls inside a unit are not recorded;
- a ``TorchFunctionMode`` that records tensor functions called outside units (a residual ``+``, ``x[:, 0]``).

Each recorded tensor remembers the call that produced it, so every call knows where its tensor inputs come from. A
tensor that no graph input reaches (a position table, a constant mask) is a *constant*: calls on constants only are
dropped, and a call that mixes graph tensors with constants keeps only its graph inputs as edges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

from backend.core.engines.model_import.families import POSITION_TABLES, class_name, in_family
from backend.core.engines.model_import.mapping import is_mappable_type

GRAPH_INPUT = -1  # producer index of a graph input


@dataclass
class Source:
    """Where a tensor comes from: a graph input (``call`` = GRAPH_INPUT, ``name``) or output ``index`` of a call."""

    call: int
    index: int = 0
    name: str = ""


@dataclass(frozen=True)
class Constant:
    """A constant tensor the model owns: a ``parameter``, or the first rows of a ``positions`` table (module path)."""

    kind: str
    path: str
    shape: torch.Size


@dataclass
class Call:
    """One recorded unit call or tensor function."""

    kind: str  # "module" | "function"
    target: str  # module path, or function name
    module: nn.Module | None
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    inputs: list[Source]  # graph tensors among the arguments, in order
    tensor_args: int  # all tensor arguments, graph or constant
    outputs: list[torch.Tensor] = field(default_factory=list)
    graph_ids: list[int] = field(default_factory=list)  # ids of the graph tensors among the arguments, in order
    context: str = ""  # path of the innermost module whose forward made the call ("" = the model's own)
    absorbed: int = 0  # weights of dropped constant-only calls whose results this call uses (a position table)
    constants: list[Constant | None] = field(default_factory=list)  # what each constant argument is, when known


@dataclass
class Trace:
    calls: list[Call]
    inputs: dict[str, torch.Tensor]
    outputs: dict[str, Source]  # graph output name -> source
    output_tensors: dict[str, torch.Tensor]
    tied: dict[str, list[str]] = field(default_factory=dict)  # parameter name -> the other names of the same tensor


def is_unit(module: nn.Module, root: nn.Module, forced: frozenset[str] = frozenset(), path: str = "") -> bool:
    """Whether a module becomes one node: a library layer, an attention block, a module that owns weights directly,
    or one ``forced`` (by path: a library module whose children cannot stand alone). Other modules (containers, a
    weightless activation class) are looked into."""
    if module is root or isinstance(module, nn.ModuleList | nn.ModuleDict | nn.Sequential):
        return False
    if path in forced:
        return True
    if is_mappable_type(module) or in_family(module) or "attention" in type(module).__name__.lower():
        return True
    return any(p is not None for p in module._parameters.values())


class _Recorder(TorchFunctionMode):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.calls: list[Call] = []
        self.sources: dict[int, Source] = {}
        self.keep: list[torch.Tensor] = []  # recorded tensors stay alive, so their ids are not reused
        self.constant_weights: dict[int, int] = {}  # constant tensor id -> weights of the calls that made it
        self.context: list[str] = []  # paths of the modules being run, innermost last
        self.constants: dict[int, Constant] = {}  # known constant tensors, by id
        self.tables: set[int] = set()  # embedding modules looked up at positions 0..T-1

    def track(self, tensor: torch.Tensor, source: Source) -> None:
        self.sources[id(tensor)] = source
        self.keep.append(tensor)

    def graph_inputs(self, values: Any) -> tuple[list[Source], int]:
        tensors = [v for v in tree_leaves(values) if isinstance(v, torch.Tensor)]
        return [self.sources[id(t)] for t in tensors if id(t) in self.sources], len(tensors)

    def graph_ids(self, values: Any) -> list[int]:
        return [id(v) for v in tree_leaves(values) if isinstance(v, torch.Tensor) and id(v) in self.sources]

    def add(self, call: Call, result: Any) -> None:
        outputs = [t for t in tree_leaves(result) if isinstance(t, torch.Tensor)]
        arguments = [t for t in tree_leaves((call.args, call.kwargs)) if isinstance(t, torch.Tensor)]
        weights = sum(self.constant_weights.get(id(t), 0) for t in arguments if id(t) not in self.sources)
        if call.module is not None:
            weights += sum(p.numel() for p in call.module.parameters()) if not call.inputs else 0
        if not call.inputs:  # only constants in: a constant out, carrying the weights that made it
            origin = self._origin(call, arguments)
            if origin is not None and outputs:
                self.constants[id(outputs[0])] = origin
                self.keep.append(outputs[0])
            for tensor in outputs[:1]:
                if weights:
                    self.constant_weights[id(tensor)] = weights
                    self.keep.append(tensor)
            return
        if not outputs:
            return
        call.absorbed = weights
        call.constants = [self.constants.get(id(t)) for t in arguments if id(t) not in self.sources]
        call.graph_ids = self.graph_ids((call.args, call.kwargs))
        call.context = self.context[-1] if self.context else ""
        index = len(self.calls)
        call.outputs = outputs
        self.calls.append(call)
        for position, tensor in enumerate(outputs):
            self.track(tensor, Source(index, position))

    def _origin(self, call: Call, arguments: list[torch.Tensor]) -> Constant | None:
        """What a constant result is: a parameter expanded over the batch, or a position table's rows 0..T-1."""
        if isinstance(call.module, nn.Embedding) and id(call.module) in self.tables:
            return Constant("positions", call.target, call.module.weight.shape)
        if call.target == "expand" and len(arguments) == 1:
            return self.constants.get(id(arguments[0]))
        return None

    def __torch_function__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if self.depth == 0:
            inputs, count = self.graph_inputs((args, kwargs))
            name = getattr(func, "__name__", str(func))
            self.add(Call("function", name, None, args, kwargs, inputs, count), result)
        return result


def record(model: nn.Module, inputs: dict[str, torch.Tensor], forced: frozenset[str] = frozenset()) -> Trace:
    """Run ``model(**inputs)`` on meta tensors and return its calls in execution order; ``forced`` module paths are
    recorded as one unit each."""
    recorder = _Recorder()
    pending: dict[int, list[tuple[list[Source], int]]] = {}
    paths = {id(m): name for name, m in model.named_modules()}
    names: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(parameter), []).append(name)
        recorder.constants.setdefault(id(parameter), Constant("parameter", name, parameter.shape))
    for module in model.modules():
        table = getattr(module, POSITION_TABLES.get(class_name(module), ""), None)
        if table is not None:
            recorder.tables.add(id(table))

    def before(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if recorder.depth == 0:
            pending.setdefault(id(module), []).append(recorder.graph_inputs((args, kwargs)))
        recorder.depth += 1

    def after(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], result: Any) -> None:
        recorder.depth -= 1
        if recorder.depth == 0:
            sources, count = pending[id(module)].pop()
            call = Call("module", paths[id(module)], module, args, kwargs, sources, count)
            recorder.add(call, result)

    def enter(path: str) -> Any:
        def hook(module: nn.Module, args: tuple[Any, ...]) -> None:
            if recorder.depth == 0:
                recorder.context.append(path)

        return hook

    def leave(path: str) -> Any:
        def hook(module: nn.Module, args: tuple[Any, ...], result: Any) -> None:
            if recorder.depth == 0 and recorder.context and recorder.context[-1] == path:
                recorder.context.pop()

        return hook

    handles = []
    for path, module in model.named_modules():
        if is_unit(module, model, forced, path):
            handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
            handles.append(module.register_forward_hook(after, with_kwargs=True))
        elif module is not model:  # where tensor functions are called from (ISS-0595)
            handles.append(module.register_forward_pre_hook(enter(path)))
            handles.append(module.register_forward_hook(leave(path)))
    for name, tensor in inputs.items():
        recorder.track(tensor, Source(GRAPH_INPUT, name=name))
    try:
        with recorder, torch.no_grad():
            result = model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    output_tensors = _named_outputs(result)
    outputs = {name: recorder.sources[id(t)] for name, t in output_tensors.items() if id(t) in recorder.sources}
    tied = {name: [n for n in group if n != name] for group in names.values() if len(group) > 1 for name in group}
    return Trace(recorder.calls, inputs, outputs, output_tensors, tied)


def _named_outputs(result: Any) -> dict[str, torch.Tensor]:
    """Graph outputs: a tensor (``out``), the tensors of a dict-like output (Hugging Face ``ModelOutput``) by key, or
    of a tuple (``out1``, ``out2``, ...)."""
    if isinstance(result, torch.Tensor):
        return {"out": result}
    if hasattr(result, "items"):
        return {str(k): v for k, v in result.items() if isinstance(v, torch.Tensor)}
    if isinstance(result, tuple | list):
        return {f"out{i + 1}": v for i, v in enumerate(result) if isinstance(v, torch.Tensor)}
    return {}
