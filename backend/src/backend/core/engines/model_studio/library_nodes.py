"""Library-backed nodes: a module of an installed, allowed library rebuilt from its class path and constructor (D2).

An imported model's layer that no component reproduces, but whose class comes from torch, torchvision, timm or
transformers, is kept as the library's own module instead of an opaque external node: the node stores the class path,
the constructor arguments recorded when the model was built (``init``) and how the model called it (``call``). Code
generation imports the class and builds it (``mgir_library``), so the node computes exactly what the original did, its
weights bind by name and the graph trains. Classes outside the allowlist, repository code (``trust_remote_code``) and
arguments that are not plain values stay external.

Values are JSON: numbers, strings, booleans, null, lists and dicts, plus tagged objects for a library config
(``{"$config": path, "values": {...}}``), a class or function (``{"$class": path}``), a ``functools.partial``
(``{"$partial": path, "args": [...], "kwargs": {...}}``), a dtype (``{"$dtype": "float32"}``) and a tuple
(``{"$tuple": [...]}``). In ``call``, ``{"$input": i}`` stands for the node's i-th input.
"""

from __future__ import annotations

import json
from typing import Any

from backend.core.engines.model_studio.component_packs import HELPERS
from backend.core.engines.model_studio.components import (
    COMPONENTS,
    Component,
    Inputs,
    Param,
    Params,
    PortSpec,
    register,
)
from backend.core.engines.model_studio.external import MAX_INPUTS, SYMBOL_MARKS, input_ports
from backend.core.engines.model_studio.shapes import DTYPES, ShapeEnv, ShapeError, TensorType

ALLOWED_PREFIXES = ("torch.", "torchvision.", "timm.", "transformers.")
CATEGORY = {"id": "library", "label": "Library modules (imported)", "icon": "artifacts"}
HELPER = "mgir_library"
FIRST = "mgir_first"
TAGS = ("$config", "$class", "$partial", "$dtype", "$tuple", "$input")
FORBIDDEN_CONFIG_KEYS = ("auto_map", "trust_remote_code")

HELPERS[HELPER] = '''def mgir_library(path: str, init: dict) -> nn.Module:
    """Build a module of an allowed installed library from its class path and recorded constructor arguments."""
    import functools
    import importlib

    allowed = ("torch.", "torchvision.", "timm.", "transformers.")

    def resolve(name: str):
        if not name.startswith(allowed):
            raise ValueError(f"{name} is not in an allowed library")
        module, _, attr = name.rpartition(".")
        return getattr(importlib.import_module(module), attr)

    def value(v):
        if isinstance(v, list):
            return [value(x) for x in v]
        if not isinstance(v, dict):
            return v
        if "$tuple" in v:
            return tuple(value(x) for x in v["$tuple"])
        if "$dtype" in v:
            return getattr(torch, v["$dtype"])
        if "$class" in v:
            return resolve(v["$class"])
        if "$partial" in v:
            return functools.partial(resolve(v["$partial"]), *value(v["args"]), **value(v["kwargs"]))
        if "$config" in v:
            values = {k: x for k, x in v["values"].items() if k not in ("auto_map", "trust_remote_code")}
            return resolve(v["$config"]).from_dict(value(values))
        return {k: value(x) for k, x in v.items()}

    cls = resolve(path)
    if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
        raise ValueError(f"{path} is not a module class")
    return cls(*value(init.get("args", [])), **value(init.get("kwargs", {})))'''

HELPERS[FIRST] = '''def mgir_first(out):
    """The first tensor a library module returns (it may return a tuple or a model output)."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "to_tuple"):
        out = out.to_tuple()
    return out[0]'''


def allowed(path: str) -> bool:
    return isinstance(path, str) and path.startswith(ALLOWED_PREFIXES) and ".." not in path


def check_value(value: Any, where: str) -> None:
    """Raise ValueError when a stored value names a class outside the allowlist or carries remote-code keys."""
    if isinstance(value, list):
        for v in value:
            check_value(v, where)
    elif isinstance(value, dict):
        for tag in ("$config", "$class", "$partial"):
            if tag in value and not allowed(value[tag]):
                raise ValueError(f"{where} names {value[tag]!r}, which is not in an allowed library")
        if "$config" in value and any(k in (value.get("values") or {}) for k in FORBIDDEN_CONFIG_KEYS):
            raise ValueError(f"{where} carries repository code settings (auto_map / trust_remote_code)")
        for v in value.values():
            check_value(v, where)


def _rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    if not allowed(p["class_path"]):
        raise ShapeError(
            "E-PARAM-001", f"{p['class_path']!r} is not a class of an allowed library ({', '.join(ALLOWED_PREFIXES)})"
        )
    try:
        check_value(p.get("init"), "init")
        check_value(p.get("call"), "call")
    except ValueError as exc:
        raise ShapeError("E-PARAM-001", str(exc)) from exc
    shape = p.get("out_shape") or []
    if not shape:
        return {}
    dims = []
    for v in shape:
        if v in SYMBOL_MARKS:
            dims.append(env.symbol(SYMBOL_MARKS[v]))
        elif isinstance(v, int) and v > 0:
            dims.append(env.dim(v))
        else:
            raise ShapeError("E-SHAPE-001", f"Invalid recorded output dimension {v!r}")
    return {"out": TensorType(str(p.get("out_dtype") or "float32"), tuple(dims))}


def _member(p: Params) -> str:
    return f"{HELPER}({json.dumps(p['class_path'])}, {_literal(p.get('init') or {})})"


def _literal(value: Any) -> str:
    """A JSON value as Python source (true/false/null spelled as Python)."""
    return repr(json.loads(json.dumps(value)))


def _fill(value: Any, ins: list[str]) -> str:
    """A stored call argument as source: ``{"$input": i}`` becomes the i-th input's variable."""
    if isinstance(value, dict) and "$input" in value:
        return ins[int(value["$input"])]
    if isinstance(value, dict) and "$tuple" in value:
        return "(" + "".join(f"{_fill(v, ins)}, " for v in value["$tuple"]) + ")"
    return _literal(value)


def _call(ports: list[str]) -> Any:
    def call(p: Params, ins: dict[str, str], ref: str) -> str:
        values = [ins[name] for name in ports]
        template = p.get("call") or {"args": [{"$input": i} for i in range(len(ports))], "kwargs": {}}
        args = [_fill(v, values) for v in template.get("args", [])]
        args += [f"{k}={_fill(v, values)}" for k, v in (template.get("kwargs") or {}).items()]
        return f"{FIRST}({ref}({', '.join(args)}))"

    return call


def component_id(count: int) -> str:
    if not 1 <= count <= MAX_INPUTS:
        raise ValueError(f"Library nodes take 1 to {MAX_INPUTS} inputs, not {count}")
    return "core.library.Module@1" if count == 1 else f"core.library.Module{count}@1"


def is_library(op: str) -> bool:
    return op.split("@", 1)[0].startswith("core.library.")


def _component(count: int) -> Component:
    ports = input_ports(count)
    ref = component_id(count)
    return Component(
        id=ref.split("@", 1)[0],
        version=1,
        category=CATEGORY["id"],
        label="Library module" if count == 1 else f"Library module ({count} inputs)",
        summary="A layer of an installed library (torch, torchvision, timm, transformers), rebuilt from its class and "
        "constructor: it trains and its weights bind, but its inside is not shown",
        inputs=[PortSpec(name, dtype="any") for name in ports],
        outputs=["out"],
        params=[
            Param(
                "class_path",
                "text",
                description="The module's class, e.g. transformers.models.bert.modeling_bert.BertAttention",
            ),
            Param("init", "json", default={}, description="Recorded constructor arguments ({args, kwargs})"),
            Param("call", "json", default={}, description="How it is called ({args, kwargs}; $input = an input)"),
            Param("parameters", "int", default=0, minimum=0, description="Weights inside (for the totals)"),
            Param("out_shape", "int_list", default=[], description="Recorded output shape; -1 = B, -2 = T"),
            Param("out_dtype", "enum", default="float32", options=list(DTYPES), description="Recorded output dtype"),
        ],
        rule=_rule,
        count=lambda p: int(p.get("parameters") or 0),
        member=_member,
        call=_call(ports),
        helpers=(HELPER, FIRST),
        color="#5E5CE6",
    )


def components() -> list[Component]:
    return [_component(n) for n in range(1, MAX_INPUTS + 1)]


if component_id(1) not in COMPONENTS:
    register(components(), [CATEGORY])
