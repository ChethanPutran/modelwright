"""Core component library (``mgir-core``), first set (d09 §9, d19 §2.3).

Each component declares its parameters (served to the editor as JSON Schema), its ports, a shape rule, a parameter
count and its PyTorch lowering. Adding a component here is enough for the palette, the inspector, the validator and
code generation to pick it up: the frontend has no component list of its own.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from backend.core.engines.model_studio.shapes import (
    FLOATING,
    INTEGRAL,
    Fix,
    ShapeEnv,
    ShapeError,
    TensorType,
    fmt_shape,
)

REQUIRED = object()
PAIR = 2  # length of (height, width) parameters
MIN_MATRIX_RANK = 2  # matmul and channel-first ops need at least [N, C]

Params = dict[str, Any]
Inputs = dict[str, TensorType]
Rule = Callable[[ShapeEnv, Params, Inputs], dict[str, TensorType]]


@dataclass
class Param:
    name: str
    kind: str  # int | float | bool | enum | int_or_pair | padding | int_list | optional_int | text | json
    default: Any = REQUIRED
    minimum: float | None = None
    maximum: float | None = None
    options: list[str] | None = None
    description: str = ""
    infer_from: str | None = None  # "<port>:<axis>": the editor can fill the value from the incoming shape
    suggested: Any = None  # starting value the editor puts in a required field when a node is added

    @property
    def required(self) -> bool:
        return self.default is REQUIRED

    def schema(self) -> dict[str, Any]:
        base: dict[str, Any]
        if self.kind == "int":
            base = {"type": "integer"}
        elif self.kind == "optional_int":
            base = {"type": ["integer", "null"]}
        elif self.kind == "float":
            base = {"type": "number"}
        elif self.kind == "bool":
            base = {"type": "boolean"}
        elif self.kind == "enum":
            base = {"type": "string", "enum": list(self.options or [])}
        elif self.kind == "int_or_pair":
            base = {
                "oneOf": [
                    {"type": "integer"},
                    {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                ]
            }
        elif self.kind == "padding":
            base = {
                "oneOf": [
                    {"type": "integer"},
                    {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    {"type": "string", "enum": ["same", "valid"]},
                ]
            }
        elif self.kind == "int_list":
            base = {"type": "array", "items": {"type": "integer"}}
        elif self.kind == "text":
            base = {"type": "string"}
        elif self.kind == "json":
            base = {"type": "object"}
        else:
            raise ValueError(f"Unknown param kind {self.kind}")
        if self.minimum is not None:
            base["minimum"] = self.minimum
        if self.maximum is not None:
            base["maximum"] = self.maximum
        if not self.required:
            base["default"] = list(self.default) if isinstance(self.default, tuple) else self.default
        base["description"] = self.description
        base["x-kind"] = self.kind
        if self.infer_from:
            base["x-infer-from"] = self.infer_from
        if self.required:
            base["x-suggested"] = self.suggested if self.suggested is not None else 64
        return base


@dataclass
class PortSpec:
    name: str
    dtype: str = "floating"  # floating | integral | any
    rank: str = ""  # human description such as "[B, C, H, W]"
    optional: bool = False  # may stay unconnected: the shape rule does not get it and the lowering is passed None


@dataclass
class Component:
    id: str
    version: int
    category: str
    label: str
    summary: str
    inputs: list[PortSpec]
    outputs: list[str]
    params: list[Param]
    rule: Rule
    count: Callable[[Params], int] = lambda p: 0
    member: Callable[[Params], str] | None = None
    call: Callable[[Params, dict[str, str], str], str] | None = None
    checks: list[tuple[Callable[[Params], bool], str, str]] = field(default_factory=list)
    docs_url: str = ""
    color: str = "#64748b"
    icon: str = ""  # a drawing of the UI's designIcons; empty: its category's
    inline: list[str] = field(default_factory=list)
    helpers: tuple[str, ...] = ()  # helper modules from component_packs.HELPERS that the lowering uses
    optional_helpers: dict[str, Callable[[Params], bool]] = field(default_factory=dict)  # helpers some params need
    helper_sources: dict[str, str] = field(default_factory=dict)  # helpers of its own (a custom component's class)
    weight_shape: Callable[[Params], tuple[int, ...]] | None = None  # the ``weight`` another node may share
    available: bool = True  # False: an optional dependency is missing; shown in the palette as unavailable
    disabled_note: str = ""  # why it is unavailable

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}"

    def manifest(self) -> dict[str, Any]:
        required = [p.name for p in self.params if p.required]
        return {
            "id": self.ref,
            "name": self.id,
            "version": self.version,
            "category": self.category,
            "label": self.label,
            "summary": self.summary,
            "docs_url": self.docs_url,
            "inputs": [
                {"name": p.name, "dtype": p.dtype, "shape": p.rank, **({"optional": True} if p.optional else {})}
                for p in self.inputs
            ],
            "outputs": [{"name": n} for n in self.outputs],
            "params_schema": {
                "type": "object",
                "required": required,
                "properties": {p.name: p.schema() for p in self.params},
                "x-order": [p.name for p in self.params],
            },
            "rules": [{"message": message} for _, message, _ in self.checks],
            "ui": {"color": self.color, "inline_params": self.inline, "icon": self.icon or icon_of(self.category)},
            "available": self.available,
            "disabled_note": self.disabled_note,
        }


# --------------------------------------------------------------------------------------------------------------------
# Parameter normalisation
# --------------------------------------------------------------------------------------------------------------------


class ParamError(ValueError):
    def __init__(self, param: str, message: str) -> None:
        super().__init__(message)
        self.param = param


def _as_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float) or int(value) != value:
        raise ParamError(name, f"{name} must be an integer, got {value!r}")
    return int(value)


def normalize_params(component: Component, raw: Params) -> Params:
    """Apply defaults, coerce types and check ranges. Raises ParamError on the first bad value."""
    unknown = set(raw) - {p.name for p in component.params}
    if unknown:
        name = sorted(unknown)[0]
        raise ParamError(name, f"{component.label} has no parameter '{name}'")
    out: Params = {}
    for p in component.params:
        value = raw.get(p.name, p.default)
        if value is REQUIRED or (value is None and p.kind != "optional_int"):
            if p.required:
                raise ParamError(p.name, f"{p.name} is required")
            value = p.default
        out[p.name] = _coerce(p, value)
    return out


def _coerce(p: Param, value: Any) -> Any:
    if p.kind == "int":
        v = _as_int(p.name, value)
        _range(p, v)
        return v
    if p.kind == "optional_int":
        if value is None:
            return None
        v = _as_int(p.name, value)
        _range(p, v)
        return v
    if p.kind == "float":
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ParamError(p.name, f"{p.name} must be a number, got {value!r}")
        _range(p, float(value))
        return float(value)
    if p.kind == "bool":
        if not isinstance(value, bool):
            raise ParamError(p.name, f"{p.name} must be true or false, got {value!r}")
        return value
    if p.kind == "enum":
        if value not in (p.options or []):
            raise ParamError(p.name, f"{p.name} must be one of {', '.join(p.options or [])}, got {value!r}")
        return value
    if p.kind in ("int_or_pair", "padding"):
        if p.kind == "padding" and value in ("same", "valid"):
            return value
        if isinstance(value, list | tuple):
            if len(value) != PAIR:
                raise ParamError(p.name, f"{p.name} must be one integer or a pair, got {value!r}")
            pair = (_as_int(p.name, value[0]), _as_int(p.name, value[1]))
        else:
            v = _as_int(p.name, value)
            pair = (v, v)
        for v in pair:
            _range(p, v)
        return pair
    if p.kind == "int_list":
        if not isinstance(value, list | tuple):
            raise ParamError(p.name, f"{p.name} must be a list of integers, got {value!r}")
        return [_as_int(p.name, v) for v in value]
    if p.kind == "text":
        if not isinstance(value, str):
            raise ParamError(p.name, f"{p.name} must be text, got {value!r}")
        return value
    if p.kind == "json":
        if not isinstance(value, dict):
            raise ParamError(p.name, f"{p.name} must be an object, got {value!r}")
        return value
    raise ParamError(p.name, f"Unsupported parameter kind {p.kind}")


def _range(p: Param, v: float) -> None:
    if p.minimum is not None and v < p.minimum:
        raise ParamError(p.name, f"{p.name} must be ≥ {p.minimum:g}, got {v:g}")
    if p.maximum is not None and v > p.maximum:
        raise ParamError(p.name, f"{p.name} must be ≤ {p.maximum:g}, got {v:g}")


# --------------------------------------------------------------------------------------------------------------------
# Shape rule helpers
# --------------------------------------------------------------------------------------------------------------------


def expect_rank(t: TensorType, ranks: tuple[int, ...], port: str, layout: str) -> None:
    if t.rank not in ranks:
        expected = " or ".join(str(r) for r in ranks)
        raise ShapeError(
            "E-SHAPE-001",
            f"Input {port} must have rank {expected} {layout}, got rank {t.rank} {fmt_shape(t)}",
            port=port,
        )


def expect_floating(t: TensorType, port: str, label: str) -> None:
    if t.dtype not in FLOATING:
        raise ShapeError("E-DTYPE-001", f"{label} needs a floating-point input on {port}, got {t.dtype}", port=port)


def expect_dim(env: ShapeEnv, t: TensorType, axis: int, value: int, param: str, port: str, label: str) -> None:
    """Check that dim ``axis`` of ``t`` equals the parameter value, with a set-param fix."""
    dim = t.shape[axis]
    ok = env.equal(dim, sp.Integer(value), f"{label} {param}")
    if ok is False:
        actual = env.concrete(dim)
        fixes: list[Fix] = []
        if actual is not None:
            fixes.append(Fix(f"Set {param} to {actual}", {"type": "set_param", "param": param, "value": actual}))
            if axis == -1:
                fixes.append(
                    Fix(
                        f"Insert Linear({actual} → {value}) before this node",
                        {
                            "type": "insert_before",
                            "port": port,
                            "op": "core.nn.Linear@1",
                            "params": {"in_features": actual, "out_features": value},
                        },
                    )
                )
        expected = t.with_shape([sp.Integer(value) if i == axis % t.rank else d for i, d in enumerate(t.shape)])
        raise ShapeError(
            "E-SHAPE-002",
            f"{label} expects {param} = {value} but input {port} has {_dim_text(env, dim)} at dim {axis} "
            f"(input shape {fmt_shape(t)})",
            fixes=fixes,
            port=port,
            title=f"{label} {param} {value} does not match its input {_dim_text(env, dim)}",
            actual=fmt_shape(t).replace(", ", ","),
            expected=fmt_shape(expected).replace(", ", ","),
        )


def _dim_text(env: ShapeEnv, d: sp.Expr) -> str:
    v = env.concrete(d)
    text = str(sp.simplify(d)).replace(" ", "")
    return text if v is None or text == str(v) else f"{text} (= {v})"


def conv_out(size: sp.Expr, k: int, s: int, p: int, d: int) -> sp.Expr:
    return sp.floor((size + 2 * p - d * (k - 1) - 1) / s) + 1


def broadcast(env: ShapeEnv, a: TensorType, b: TensorType, label: str) -> TensorType:
    rank = max(a.rank, b.rank)
    sa = (sp.Integer(1),) * (rank - a.rank) + a.shape
    sb = (sp.Integer(1),) * (rank - b.rank) + b.shape
    out: list[sp.Expr] = []
    for i, (x, y) in enumerate(zip(sa, sb, strict=True)):
        if x == 1:
            out.append(y)
        elif y == 1:
            out.append(x)
        else:
            ok = env.equal(x, y, f"{label} dim {i - rank}")
            if ok is False:
                raise ShapeError(
                    "E-SHAPE-003",
                    f"{label}: shapes {fmt_shape(a)} and {fmt_shape(b)} cannot be broadcast "
                    f"(dim {i - rank}: {_dim_text(env, x)} vs {_dim_text(env, y)})",
                    port="b",
                )
            out.append(x)
    dtype = a.dtype if a.dtype == b.dtype else _promote(a.dtype, b.dtype)
    return TensorType(dtype, tuple(out))


def _promote(a: str, b: str) -> str:
    order = ["bool", "uint8", "int8", "int32", "int64", "float16", "bfloat16", "float32", "float64"]
    if {a, b} == {"float16", "bfloat16"}:
        return "float32"
    return max(a, b, key=order.index)


def _norm_axis(axis: int, rank: int, name: str) -> int:
    if not -rank <= axis < rank:
        raise ShapeError("E-SHAPE-001", f"{name} = {axis} is out of range for rank {rank}")
    return axis % rank


def _r(v: Any) -> str:
    return repr(tuple(v)) if isinstance(v, list | tuple) else repr(v)


def _compact(v: Any) -> Any:
    """(3, 3) -> 3 so generated code reads like hand-written PyTorch."""
    if isinstance(v, list | tuple) and len(set(v)) == 1:
        return v[0]
    return v


def _kwargs(p: Params, defaults: dict[str, Any], names: list[str] | None = None) -> str:
    """Render keyword arguments that differ from PyTorch's defaults."""
    parts = []
    for name in names or list(defaults):
        value = _compact(p[name])
        if value != _compact(defaults[name]):
            parts.append(f"{name}={_r(value)}")
    return "".join(f", {part}" for part in parts)


# --------------------------------------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------------------------------------


def _same(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    return {"out": i["x"]}


def _same_floating(label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        expect_floating(i["x"], "x", label)
        return {"out": i["x"]}

    return rule


def _linear(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "Linear")
    if x.rank < 1:
        raise ShapeError("E-SHAPE-001", "Linear needs at least one dimension", port="x")
    expect_dim(env, x, -1, p["in_features"], "in_features", "x", "Linear")
    return {"out": x.with_shape([*x.shape[:-1], sp.Integer(p["out_features"])])}


def _conv(n: int) -> Rule:
    label = f"Conv{n}d"

    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        spatial_names = ["H", "W"] if n == PAIR else ["L"]
        expect_rank(x, (n + 2,), "x", "[B, C, " + ", ".join(spatial_names) + "]")
        expect_dim(env, x, 1, p["in_channels"], "in_channels", "x", label)
        ks, ss, ds = _tuple(p["kernel_size"], n), _tuple(p["stride"], n), _tuple(p["dilation"], n)
        pad = p["padding"]
        spatial: list[sp.Expr] = []
        for k in range(n):
            size = x.shape[2 + k]
            if pad == "same":
                spatial.append(size)
            else:
                pk = 0 if pad == "valid" else _tuple(pad, n)[k]
                spatial.append(conv_out(size, ks[k], ss[k], pk, ds[k]))
        for k, d in enumerate(spatial):
            v = env.concrete(d)
            if v is not None and v < 1:
                raise ShapeError(
                    "E-SHAPE-002",
                    f"{label} output size along spatial dim {k} would be {v}: the input "
                    f"({fmt_shape(x)}) is smaller than the kernel",
                    fixes=[Fix("Set padding = 'same'", {"type": "set_param", "param": "padding", "value": "same"})],
                    port="x",
                )
        return {"out": x.with_shape([x.shape[0], sp.Integer(p["out_channels"]), *spatial])}

    return rule


def _tuple(v: Any, n: int) -> tuple[int, ...]:
    if isinstance(v, tuple | list):
        return tuple(v)[:n] if n <= len(v) else tuple(v) * n
    return (int(v),) * n


def _conv_transpose2d(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "ConvTranspose2d")
    expect_rank(x, (4,), "x", "[B, C, H, W]")
    expect_dim(env, x, 1, p["in_channels"], "in_channels", "x", "ConvTranspose2d")
    k, s, pad, op = p["kernel_size"], p["stride"], p["padding"], p["output_padding"]
    spatial = [(x.shape[2 + a] - 1) * s[a] - 2 * pad[a] + (k[a] - 1) + op[a] + 1 for a in range(2)]
    return {"out": x.with_shape([x.shape[0], sp.Integer(p["out_channels"]), *spatial])}


def _conv_transpose1d(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "ConvTranspose1d")
    expect_rank(x, (3,), "x", "[B, C, L]")
    expect_dim(env, x, 1, p["in_channels"], "in_channels", "x", "ConvTranspose1d")
    length = (x.shape[2] - 1) * p["stride"] - 2 * p["padding"] + p["kernel_size"] + p["output_padding"]
    return {"out": x.with_shape([x.shape[0], sp.Integer(p["out_channels"]), length])}


def _pool2d(label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        expect_rank(x, (4,), "x", "[B, C, H, W]")
        k = p["kernel_size"]
        s = p["stride"] if p["stride"] is not None else None
        s_pair = k if s is None else (s, s)
        pad = p["padding"]
        spatial = [conv_out(x.shape[2 + a], k[a], s_pair[a], pad[a], 1) for a in range(2)]
        for a, d in enumerate(spatial):
            v = env.concrete(d)
            if v is not None and v < 1:
                raise ShapeError(
                    "E-SHAPE-002",
                    f"{label} kernel {k} is larger than the input {fmt_shape(x)} along spatial dim {a}",
                    port="x",
                )
        return {"out": x.with_shape([x.shape[0], x.shape[1], *spatial])}

    return rule


def _adaptive_pool2d(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "AdaptiveAvgPool2d")
    expect_rank(x, (4,), "x", "[B, C, H, W]")
    oh, ow = p["output_size"]
    return {"out": x.with_shape([x.shape[0], x.shape[1], sp.Integer(oh), sp.Integer(ow)])}


# 3D (video clips [B, C, T, H, W]): a time size and one spatial size per window, so (1, 3, 3) kernels need no new
# parameter kind.
def _sizes3d(p: Params, name: str) -> tuple[int, int, int]:
    return int(p[f"{name}_time"]), int(p[name]), int(p[name])


def _conv3d(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "Conv3d")
    expect_rank(x, (5,), "x", "[B, C, T, H, W]")
    expect_dim(env, x, 1, p["in_channels"], "in_channels", "x", "Conv3d")
    ks, ss, ps = _sizes3d(p, "kernel_size"), _sizes3d(p, "stride"), _sizes3d(p, "padding")
    out = [conv_out(x.shape[2 + a], ks[a], ss[a], ps[a], 1) for a in range(3)]
    _check_positive(env, out, x, "Conv3d")
    return {"out": x.with_shape([x.shape[0], sp.Integer(p["out_channels"]), *out])}


def _check_positive(env: ShapeEnv, dims: list[sp.Expr], x: TensorType, label: str) -> None:
    for a, d in enumerate(dims):
        v = env.concrete(d)
        if v is not None and v < 1:
            axis = ("T", "H", "W")[a]
            raise ShapeError(
                "E-SHAPE-002", f"{label} window is larger than the input {fmt_shape(x)} along {axis}", port="x"
            )


def _max_pool3d(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "MaxPool3d")
    expect_rank(x, (5,), "x", "[B, C, T, H, W]")
    ks = _sizes3d(p, "kernel_size")
    out = [conv_out(x.shape[2 + a], ks[a], ks[a], 0, 1) for a in range(3)]  # stride = kernel, as PyTorch's default
    _check_positive(env, out, x, "MaxPool3d")
    return {"out": x.with_shape([x.shape[0], x.shape[1], *out])}


def _adaptive_pool3d(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "AdaptiveAvgPool3d")
    expect_rank(x, (5,), "x", "[B, C, T, H, W]")
    t, side = sp.Integer(p["output_time"]), sp.Integer(p["output_size"])
    return {"out": x.with_shape([x.shape[0], x.shape[1], t, side, side])}


def _batchnorm(ranks: tuple[int, ...], layout: str, label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        expect_rank(x, ranks, "x", layout)
        expect_dim(env, x, 1, p["num_features"], "num_features", "x", label)
        return {"out": x}

    return rule


def _last_dim_norm(label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        if x.rank < 1:
            raise ShapeError("E-SHAPE-001", f"{label} needs at least one dimension", port="x")
        expect_dim(env, x, -1, p["normalized_shape"], "normalized_shape", "x", label)
        return {"out": x}

    return rule


def _groupnorm(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "GroupNorm")
    if x.rank < MIN_MATRIX_RANK:
        raise ShapeError("E-SHAPE-001", "GroupNorm needs an input of rank ≥ 2 [B, C, ...]", port="x")
    expect_dim(env, x, 1, p["num_channels"], "num_channels", "x", "GroupNorm")
    return {"out": x}


def _softmax(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "Softmax")
    _norm_axis(p["dim"], x.rank, "dim")
    return {"out": x}


def _embedding(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    if x.dtype not in INTEGRAL:
        raise ShapeError(
            "E-DTYPE-001",
            f"Embedding needs integer token ids, but its input is {x.dtype}",
            fixes=[Fix("Change the graph input dtype to int64", {"type": "set_input_dtype", "value": "int64"})],
            port="x",
        )
    return {"out": TensorType("float32", (*x.shape, sp.Integer(p["embedding_dim"])))}


def _recurrent(label: str, has_cell: bool) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        expect_rank(x, (3,), "x", "[B, T, F] (batch first)")
        expect_dim(env, x, -1, p["input_size"], "input_size", "x", label)
        dirs = 2 if p["bidirectional"] else 1
        h = sp.Integer(p["hidden_size"])
        out = {
            "out": x.with_shape([x.shape[0], x.shape[1], h * dirs]),
            "h_n": x.with_shape([sp.Integer(p["num_layers"] * dirs), x.shape[0], h]),
        }
        if has_cell:
            out["c_n"] = out["h_n"]
        return out

    return rule


def _self_attention(param: str, label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        expect_rank(x, (3,), "x", "[B, T, E] (batch first)")
        expect_dim(env, x, -1, p[param], param, "x", label)
        return {"out": x}

    return rule


def _flatten(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    if x.rank == 0:
        raise ShapeError("E-SHAPE-001", "Flatten needs at least one dimension", port="x")
    start, end = _norm_axis(p["start_dim"], x.rank, "start_dim"), _norm_axis(p["end_dim"], x.rank, "end_dim")
    if start > end:
        raise ShapeError("E-PARAM-002", f"start_dim ({p['start_dim']}) must not come after end_dim ({p['end_dim']})")
    merged = sp.Integer(1)
    for d in x.shape[start : end + 1]:
        merged = merged * d
    return {"out": x.with_shape([*x.shape[:start], merged, *x.shape[end + 1 :]])}


def _binary(label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        return {"out": broadcast(env, i["a"], i["b"], label)}

    return rule


def _matmul(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    a, b = i["a"], i["b"]
    if a.rank < MIN_MATRIX_RANK or b.rank < MIN_MATRIX_RANK:
        raise ShapeError(
            "E-SHAPE-001",
            "matmul needs inputs of rank ≥ 2 in this version",
            port="a" if a.rank < MIN_MATRIX_RANK else "b",
        )
    ok = env.equal(a.shape[-1], b.shape[-2], "matmul inner dim")
    if ok is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"matmul inner dims differ: a {fmt_shape(a)} has {_dim_text(env, a.shape[-1])} columns, "
            f"b {fmt_shape(b)} has {_dim_text(env, b.shape[-2])} rows",
            port="b",
        )
    batch_a = TensorType(a.dtype, a.shape[:-2])
    batch_b = TensorType(b.dtype, b.shape[:-2])
    batch = broadcast(env, batch_a, batch_b, "matmul batch dims")
    return {"out": TensorType(batch.dtype, (*batch.shape, a.shape[-2], b.shape[-1]))}


def _concat(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    a, b = i["a"], i["b"]
    if a.rank != b.rank:
        raise ShapeError("E-SHAPE-001", f"concat inputs differ in rank: {fmt_shape(a)} vs {fmt_shape(b)}", port="b")
    axis = _norm_axis(p["dim"], a.rank, "dim")
    out = list(a.shape)
    for k in range(a.rank):
        if k == axis:
            out[k] = a.shape[k] + b.shape[k]
        elif env.equal(a.shape[k], b.shape[k], f"concat dim {k}") is False:
            raise ShapeError(
                "E-SHAPE-002",
                f"concat along dim {p['dim']}: the other dims must match, but dim {k} is "
                f"{_dim_text(env, a.shape[k])} in a and {_dim_text(env, b.shape[k])} in b",
                port="b",
            )
    return {"out": TensorType(_promote(a.dtype, b.dtype), tuple(out))}


def _reshape(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    target = list(p["shape"])
    if sum(1 for v in target if v == -1) > 1:
        raise ShapeError("E-PARAM-002", "Only one dimension of shape can be -1")
    if any(v == 0 or v < -1 for v in target):
        raise ShapeError("E-PARAM-002", "shape entries must be positive or -1")
    kept = list(x.shape[:1]) if p["keep_batch"] else []
    source = x.shape[1:] if p["keep_batch"] else x.shape
    total = sp.Integer(1)
    for d in source:
        total = total * d
    known = math.prod(v for v in target if v != -1)
    dims: list[sp.Expr] = [sp.Integer(v) for v in target]
    if -1 in target:
        inferred = sp.simplify(total / known)
        total_value = env.concrete(total)
        if total_value is not None and total_value % known != 0:
            raise ShapeError(
                "E-SHAPE-002",
                f"reshape: {total_value} elements per sample cannot be split into {target}",
                port="x",
            )
        dims[target.index(-1)] = inferred
    elif env.equal(total, sp.Integer(known), "reshape element count") is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"reshape: input has {_dim_text(env, total)} elements per sample but shape {target} holds {known}",
            fixes=[Fix("Use -1 for one dimension", {"type": "set_param", "param": "shape", "value": [-1]})],
            port="x",
        )
    return {"out": x.with_shape([*kept, *dims])}


def _permute(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    dims = [_norm_axis(d, x.rank, "dims") for d in p["dims"]]
    if sorted(dims) != list(range(x.rank)):
        raise ShapeError(
            "E-PARAM-002",
            f"dims {p['dims']} must be a permutation of 0..{x.rank - 1} for input {fmt_shape(x)}",
            port="x",
        )
    return {"out": x.with_shape([x.shape[d] for d in dims])}


def _mean(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "mean")
    axis = _norm_axis(p["dim"], x.rank, "dim")
    shape = list(x.shape)
    if p["keepdim"]:
        shape[axis] = sp.Integer(1)
    else:
        shape.pop(axis)
    return {"out": x.with_shape(shape)}


def _select(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    axis = _norm_axis(p["dim"], x.rank, "dim")
    size = env.concrete(x.shape[axis])
    if size is not None and not -size <= p["index"] < size:
        raise ShapeError("E-SHAPE-002", f"select index {p['index']} is out of range for size {size}", port="x")
    return {"out": x.with_shape([d for k, d in enumerate(x.shape) if k != axis])}


def _narrow(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    axis = _norm_axis(p["dim"], x.rank, "dim")
    size = env.concrete(x.shape[axis])
    if size is not None and p["start"] + p["length"] > size:
        raise ShapeError(
            "E-SHAPE-002", f"narrow takes {p['start']} to {p['start'] + p['length']}, but the size is {size}", port="x"
        )
    return {"out": x.with_shape([sp.Integer(p["length"]) if k == axis else d for k, d in enumerate(x.shape)])}


# --------------------------------------------------------------------------------------------------------------------
# Parameter counts
# --------------------------------------------------------------------------------------------------------------------


def _rnn_count(gates: int) -> Callable[[Params], int]:
    def count(p: Params) -> int:
        h, dirs = p["hidden_size"], 2 if p["bidirectional"] else 1
        total = 0
        for layer in range(p["num_layers"]):
            inp = p["input_size"] if layer == 0 else h * dirs
            per_dir = gates * h * (inp + h) + (2 * gates * h if p["bias"] else 0)
            total += per_dir * dirs
        return total

    return count


def _mha_count(e: int, bias: bool) -> int:
    return 4 * e * e + (4 * e if bias else 0)


def _kv_heads(p: Params) -> int:
    return int(p["num_kv_heads"] or p["num_heads"])


def _attention_helper(p: Params) -> bool:
    """Grouped-query heads or rotary positions need ``MgirAttention``; otherwise ``MgirMultiheadAttention`` is used."""
    return bool(p["rope"]) or _kv_heads(p) != p["num_heads"]


def _attention_count(p: Params) -> int:
    e, bias = int(p["embed_dim"]), bool(p["bias"])
    if not _attention_helper(p):
        return _mha_count(e, bias)
    kv = _kv_heads(p) * (e // int(p["num_heads"]))
    return 2 * e * e + 2 * e * kv + ((2 * e + 2 * kv) if bias else 0)


def _attention_member(p: Params) -> str:
    if _attention_helper(p):
        return (
            f"MgirAttention({p['embed_dim']}, {p['num_heads']}, {_kv_heads(p)}, causal={p['causal']!r}, "
            f"rope={p['rope']!r}, rope_base={p['rope_base']!r}, dropout={p['dropout']!r}, bias={p['bias']!r})"
        )
    return (
        f"MgirMultiheadAttention({p['embed_dim']}, {p['num_heads']}"
        f"{_kwargs(p, {'causal': False, 'dropout': 0.0, 'bias': True})})"
    )


# --------------------------------------------------------------------------------------------------------------------
# Catalogue
# --------------------------------------------------------------------------------------------------------------------

TORCH_DOCS = "https://pytorch.org/docs/stable/generated/torch.nn.{}.html"


def _call_self(p: Params, ins: dict[str, str], ref: str) -> str:
    return f"{ref}({ins['x']})"


REDUCTIONS = ["mean", "sum", "none"]
CLASS_LOGITS_RANK = 2  # cross-entropy logits are [N, C]


def _reduced(t: TensorType, p: Params) -> TensorType:
    return t if p["reduction"] == "none" else t.with_shape([])


def _cross_entropy(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    pred, target = i["pred"], i["target"]
    expect_rank(pred, (CLASS_LOGITS_RANK,), "pred", "[N, classes]")
    expect_floating(pred, "pred", "Cross-entropy")
    if target.dtype not in INTEGRAL:
        raise ShapeError(
            "E-DTYPE-001", f"Cross-entropy needs class indices (int64) on target, got {target.dtype}", port="target"
        )
    expect_rank(target, (1,), "target", "[N]")
    if env.equal(pred.shape[0], target.shape[0], "cross-entropy batch") is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"pred has {fmt_shape(pred)} but target has {fmt_shape(target)}: the batch sizes differ",
            port="target",
        )
    return {"out": _reduced(target.with_shape(target.shape, "float32"), p)}


def _same_shape_loss(label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        pred, target = i["pred"], i["target"]
        expect_floating(pred, "pred", label)
        expect_floating(target, "target", label)
        if pred.rank != target.rank or any(
            env.equal(a, b, f"{label} shape") is False for a, b in zip(pred.shape, target.shape, strict=True)
        ):
            raise ShapeError(
                "E-SHAPE-002",
                f"{label} needs pred and target of the same shape; got {fmt_shape(pred)} and {fmt_shape(target)}",
                port="target",
            )
        return {"out": _reduced(pred, p)}

    return rule


def _loss_member(cls: str, defaults: dict[str, Any]) -> Callable[[Params], str]:
    def member(p: Params) -> str:
        return f"nn.{cls}({_kwargs(p, defaults).removeprefix(', ')})"

    return member


def _loss_call(p: Params, ins: dict[str, str], ref: str) -> str:
    return f"{ref}({ins['pred']}, {ins['target']})"


def _reduction() -> Param:
    return Param("reduction", "enum", default="mean", options=REDUCTIONS, description="How to combine per-item losses")


def _plain_member(name: str) -> Callable[[Params], str]:
    def member(p: Params) -> str:
        return f"nn.{name}()"

    return member


def _pool_member(cls: str) -> Callable[[Params], str]:
    def member(p: Params) -> str:
        return f"nn.{cls}(kernel_size={_r(_compact(p['kernel_size']))}{_kwargs(p, {'stride': None, 'padding': 0})})"

    return member


def _act(
    name: str, label: str, summary: str, extra: list[Param] | None = None, member: Callable[[Params], str] | None = None
) -> Component:
    return Component(
        id=f"core.act.{name}",
        version=1,
        category="activation",
        label=label,
        summary=summary,
        inputs=[PortSpec("x")],
        outputs=["out"],
        params=extra or [],
        rule=_same_floating(label),
        member=member or _plain_member(name),
        call=_call_self,
        docs_url=TORCH_DOCS.format(name),
        color="#16a34a",
    )


def _build() -> list[Component]:
    def conv_params() -> list[Param]:
        return [
            Param("in_channels", "int", minimum=1, description="Input channels", infer_from="x:1"),
            Param("out_channels", "int", minimum=1, description="Output channels (filters)", suggested=32),
            Param("kernel_size", "int_or_pair", default=3, minimum=1, description="Kernel size"),
            Param("stride", "int_or_pair", default=1, minimum=1, description="Stride"),
            Param("padding", "padding", default=0, minimum=0, description="Zero padding, or 'same' / 'valid'"),
            Param("dilation", "int_or_pair", default=1, minimum=1, description="Dilation"),
            Param("groups", "int", default=1, minimum=1, description="Blocked connections from input to output"),
            Param("bias", "bool", default=True, description="Learn an additive bias"),
        ]

    groups_check = (
        lambda p: p["in_channels"] % p["groups"] == 0 and p["out_channels"] % p["groups"] == 0,
        "in_channels and out_channels must both be divisible by groups",
        "groups",
    )
    same_stride_check = (
        lambda p: not (p["padding"] == "same" and max(_tuple(p["stride"], 2)) > 1),
        "padding='same' is not supported for strided convolutions in PyTorch",
        "padding",
    )

    def conv_member(n: int) -> Callable[[Params], str]:
        def member(p: Params) -> str:
            q = dict(p)
            for key in ("kernel_size", "stride", "dilation"):
                q[key] = _tuple(p[key], n)
            if not isinstance(p["padding"], str):
                q["padding"] = _tuple(p["padding"], n)
            defaults = {"stride": 1, "padding": 0, "dilation": 1, "groups": 1, "bias": True}
            return (
                f"nn.Conv{n}d({p['in_channels']}, {p['out_channels']}, kernel_size={_r(_compact(q['kernel_size']))}"
                f"{_kwargs(q, defaults)})"
            )

        return member

    def conv_count(n: int) -> Callable[[Params], int]:
        return lambda p: (
            p["out_channels"] * (p["in_channels"] // p["groups"]) * math.prod(_tuple(p["kernel_size"], n))
            + (p["out_channels"] if p["bias"] else 0)
        )

    def rnn_params() -> list[Param]:
        return [
            Param("input_size", "int", minimum=1, description="Features per time step", infer_from="x:-1"),
            Param("hidden_size", "int", default=128, minimum=1, description="Hidden state size"),
            Param("num_layers", "int", default=1, minimum=1, maximum=64, description="Stacked layers"),
            Param("bias", "bool", default=True, description="Learn bias weights"),
            Param("dropout", "float", default=0.0, minimum=0.0, maximum=1.0, description="Dropout between layers"),
            Param("bidirectional", "bool", default=False, description="Run forwards and backwards"),
        ]

    def rnn_member(cls: str) -> Callable[[Params], str]:
        defaults = {"num_layers": 1, "bias": True, "dropout": 0.0, "bidirectional": False}
        return lambda p: f"nn.{cls}({p['input_size']}, {p['hidden_size']}, batch_first=True{_kwargs(p, defaults)})"

    def unary_fn(template: str) -> Callable[[Params, dict[str, str], str], str]:
        return lambda p, ins, ref: template.format(x=ins.get("x", ""), a=ins.get("a", ""), b=ins.get("b", ""), **p)

    return [
        # ---- MLP -----------------------------------------------------------------------------------------------
        Component(
            id="core.nn.Linear",
            version=1,
            category="mlp",
            label="Linear",
            summary="Fully connected layer on the last dimension: [..., in] → [..., out]",
            inputs=[PortSpec("x", rank="[..., in_features]")],
            outputs=["out"],
            params=[
                Param("in_features", "int", minimum=1, description="Size of the last input dim", infer_from="x:-1"),
                Param("out_features", "int", minimum=1, description="Output size"),
                Param("bias", "bool", default=True, description="Learn an additive bias"),
            ],
            rule=_linear,
            count=lambda p: p["in_features"] * p["out_features"] + (p["out_features"] if p["bias"] else 0),
            weight_shape=lambda p: (p["out_features"], p["in_features"]),
            member=lambda p: f"nn.Linear({p['in_features']}, {p['out_features']}{_kwargs(p, {'bias': True})})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("Linear"),
            color="#2563eb",
            inline=["out_features"],
        ),
        # ---- CNN -----------------------------------------------------------------------------------------------
        Component(
            id="core.nn.Conv1d",
            version=1,
            category="cnn",
            label="Conv1d",
            summary="1D convolution over [B, C, L]",
            inputs=[PortSpec("x", rank="[B, C, L]")],
            outputs=["out"],
            params=conv_params(),
            rule=_conv(1),
            count=conv_count(1),
            member=conv_member(1),
            call=_call_self,
            checks=[groups_check, same_stride_check],
            docs_url=TORCH_DOCS.format("Conv1d"),
            color="#7c3aed",
            inline=["out_channels", "kernel_size"],
        ),
        Component(
            id="core.nn.Conv2d",
            version=1,
            category="cnn",
            label="Conv2d",
            summary="2D convolution over [B, C, H, W]",
            inputs=[PortSpec("x", rank="[B, C, H, W]")],
            outputs=["out"],
            params=conv_params(),
            rule=_conv(2),
            count=conv_count(2),
            member=conv_member(2),
            call=_call_self,
            checks=[groups_check, same_stride_check],
            docs_url=TORCH_DOCS.format("Conv2d"),
            color="#7c3aed",
            inline=["out_channels", "kernel_size", "stride"],
        ),
        Component(
            id="core.nn.ConvTranspose1d",
            version=1,
            category="cnn",
            label="ConvTranspose1d",
            summary="Transposed 1D convolution (upsampling) over [B, C, L]",
            inputs=[PortSpec("x", rank="[B, C, L]")],
            outputs=["out"],
            params=[
                Param("in_channels", "int", minimum=1, description="Input channels", infer_from="x:1"),
                Param("out_channels", "int", minimum=1, description="Output channels", suggested=32),
                Param("kernel_size", "int", default=4, minimum=1, description="Kernel size"),
                Param("stride", "int", default=2, minimum=1, description="Stride"),
                Param("padding", "int", default=0, minimum=0, description="Padding"),
                Param("output_padding", "int", default=0, minimum=0, description="Extra output size"),
                Param("bias", "bool", default=True, description="Learn an additive bias"),
            ],
            rule=_conv_transpose1d,
            count=lambda p: (
                p["in_channels"] * p["out_channels"] * p["kernel_size"] + (p["out_channels"] if p["bias"] else 0)
            ),
            member=lambda p: (
                f"nn.ConvTranspose1d({p['in_channels']}, {p['out_channels']}, kernel_size={p['kernel_size']}"
                f"{_kwargs(p, {'stride': 1, 'padding': 0, 'output_padding': 0, 'bias': True})})"
            ),
            call=_call_self,
            checks=[
                (
                    lambda p: p["output_padding"] < p["stride"],
                    "output_padding must be smaller than stride",
                    "output_padding",
                )
            ],
            docs_url=TORCH_DOCS.format("ConvTranspose1d"),
            color="#7c3aed",
            inline=["out_channels", "stride"],
        ),
        Component(
            id="core.nn.ConvTranspose2d",
            version=1,
            category="cnn",
            label="ConvTranspose2d",
            summary="Transposed 2D convolution (upsampling) over [B, C, H, W]",
            inputs=[PortSpec("x", rank="[B, C, H, W]")],
            outputs=["out"],
            params=[
                Param("in_channels", "int", minimum=1, description="Input channels", infer_from="x:1"),
                Param("out_channels", "int", minimum=1, description="Output channels", suggested=32),
                Param("kernel_size", "int_or_pair", default=2, minimum=1, description="Kernel size"),
                Param("stride", "int_or_pair", default=2, minimum=1, description="Stride"),
                Param("padding", "int_or_pair", default=0, minimum=0, description="Padding"),
                Param("output_padding", "int_or_pair", default=0, minimum=0, description="Extra output size"),
                Param("bias", "bool", default=True, description="Learn an additive bias"),
            ],
            rule=_conv_transpose2d,
            count=lambda p: (
                p["in_channels"] * p["out_channels"] * math.prod(p["kernel_size"])
                + (p["out_channels"] if p["bias"] else 0)
            ),
            member=lambda p: (
                f"nn.ConvTranspose2d({p['in_channels']}, {p['out_channels']}, "
                f"kernel_size={_r(_compact(p['kernel_size']))}"
                f"{_kwargs(p, {'stride': 1, 'padding': 0, 'output_padding': 0, 'bias': True})})"
            ),
            call=_call_self,
            checks=[
                (
                    lambda p: all(o < s for o, s in zip(p["output_padding"], p["stride"], strict=True)),
                    "output_padding must be smaller than stride",
                    "output_padding",
                )
            ],
            docs_url=TORCH_DOCS.format("ConvTranspose2d"),
            color="#7c3aed",
            inline=["out_channels", "stride"],
        ),
        *[
            Component(
                id=f"core.nn.{cls}",
                version=1,
                category="cnn",
                label=cls,
                summary=summary,
                inputs=[PortSpec("x", rank="[B, C, H, W]")],
                outputs=["out"],
                params=[
                    Param("kernel_size", "int_or_pair", default=2, minimum=1, description="Window size"),
                    Param("stride", "optional_int", default=None, minimum=1, description="Stride (default: kernel)"),
                    Param("padding", "int_or_pair", default=0, minimum=0, description="Implicit padding"),
                ],
                rule=_pool2d(cls),
                member=_pool_member(cls),
                call=_call_self,
                checks=[
                    (
                        lambda p: all(2 * pd <= k for pd, k in zip(p["padding"], p["kernel_size"], strict=True)),
                        "padding must be at most half of kernel_size",
                        "padding",
                    )
                ],
                docs_url=TORCH_DOCS.format(cls),
                color="#a855f7",
                inline=["kernel_size"],
            )
            for cls, summary in (
                ("MaxPool2d", "2D max pooling over [B, C, H, W]"),
                ("AvgPool2d", "2D average pooling over [B, C, H, W]"),
            )
        ],
        Component(
            id="core.nn.AdaptiveAvgPool2d",
            version=1,
            category="cnn",
            label="AdaptiveAvgPool2d",
            summary="Average-pool to a fixed output size; (1, 1) gives global average pooling",
            inputs=[PortSpec("x", rank="[B, C, H, W]")],
            outputs=["out"],
            params=[Param("output_size", "int_or_pair", default=1, minimum=1, description="Output (H, W)")],
            rule=_adaptive_pool2d,
            member=lambda p: f"nn.AdaptiveAvgPool2d({_r(_compact(p['output_size']))})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("AdaptiveAvgPool2d"),
            color="#a855f7",
            inline=["output_size"],
        ),
        # ---- 3D (video clips) ------------------------------------------------------------------------------------
        Component(
            id="core.nn.Conv3d",
            version=1,
            category="cnn",
            label="Conv3d",
            summary="3D convolution over video clips [B, C, T, H, W]",
            inputs=[PortSpec("x", rank="[B, C, T, H, W]")],
            outputs=["out"],
            params=[
                Param("in_channels", "int", minimum=1, description="Input channels", infer_from="x:1"),
                Param("out_channels", "int", minimum=1, description="Output channels (filters)", suggested=32),
                Param("kernel_size", "int", default=3, minimum=1, description="Kernel height and width"),
                Param("kernel_size_time", "int", default=3, minimum=1, description="Kernel length in frames"),
                Param("stride", "int", default=1, minimum=1, description="Stride in height and width"),
                Param("stride_time", "int", default=1, minimum=1, description="Stride in frames"),
                Param("padding", "int", default=0, minimum=0, description="Zero padding in height and width"),
                Param("padding_time", "int", default=0, minimum=0, description="Zero padding in frames"),
                Param("bias", "bool", default=True, description="Learn an additive bias"),
            ],
            rule=_conv3d,
            count=lambda p: (
                p["out_channels"] * p["in_channels"] * p["kernel_size_time"] * p["kernel_size"] ** 2
                + (p["out_channels"] if p["bias"] else 0)
            ),
            member=lambda p: (
                f"nn.Conv3d({p['in_channels']}, {p['out_channels']}, "
                f"kernel_size={_r(_compact(_sizes3d(p, 'kernel_size')))}"
                + (f", stride={_r(_compact(_sizes3d(p, 'stride')))}" if _sizes3d(p, "stride") != (1, 1, 1) else "")
                + (f", padding={_r(_compact(_sizes3d(p, 'padding')))}" if _sizes3d(p, "padding") != (0, 0, 0) else "")
                + ("" if p["bias"] else ", bias=False")
                + ")"
            ),
            call=_call_self,
            docs_url=TORCH_DOCS.format("Conv3d"),
            color="#7c3aed",
            inline=["out_channels", "kernel_size", "kernel_size_time"],
        ),
        Component(
            id="core.nn.MaxPool3d",
            version=1,
            category="cnn",
            label="MaxPool3d",
            summary="3D max pooling over [B, C, T, H, W] (stride = window)",
            inputs=[PortSpec("x", rank="[B, C, T, H, W]")],
            outputs=["out"],
            params=[
                Param("kernel_size", "int", default=2, minimum=1, description="Window height and width"),
                Param("kernel_size_time", "int", default=1, minimum=1, description="Window length in frames"),
            ],
            rule=_max_pool3d,
            member=lambda p: f"nn.MaxPool3d({_r(_compact(_sizes3d(p, 'kernel_size')))})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("MaxPool3d"),
            color="#a855f7",
            inline=["kernel_size", "kernel_size_time"],
        ),
        Component(
            id="core.nn.AdaptiveAvgPool3d",
            version=1,
            category="cnn",
            label="AdaptiveAvgPool3d",
            summary="Average-pool a clip to a fixed size; 1 and 1 give global average pooling over time and space",
            inputs=[PortSpec("x", rank="[B, C, T, H, W]")],
            outputs=["out"],
            params=[
                Param("output_size", "int", default=1, minimum=1, description="Output height and width"),
                Param("output_time", "int", default=1, minimum=1, description="Output frames"),
            ],
            rule=_adaptive_pool3d,
            member=lambda p: f"nn.AdaptiveAvgPool3d({_r(_compact((p['output_time'], p['output_size'], p['output_size'])))})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("AdaptiveAvgPool3d"),
            color="#a855f7",
            inline=["output_size"],
        ),
        # ---- Normalisation -------------------------------------------------------------------------------------
        Component(
            id="core.nn.BatchNorm1d",
            version=1,
            category="norm",
            label="BatchNorm1d",
            summary="Batch normalisation over [B, C] or [B, C, L]",
            inputs=[PortSpec("x", rank="[B, C] or [B, C, L]")],
            outputs=["out"],
            params=[
                Param("num_features", "int", minimum=1, description="Channels C", infer_from="x:1"),
                Param("eps", "float", default=1e-5, minimum=0.0, description="Added to the variance"),
                Param("momentum", "float", default=0.1, minimum=0.0, maximum=1.0, description="Running-stat momentum"),
            ],
            rule=_batchnorm((2, 3), "[B, C] or [B, C, L]", "BatchNorm1d"),
            count=lambda p: 2 * p["num_features"],
            member=lambda p: f"nn.BatchNorm1d({p['num_features']}{_kwargs(p, {'eps': 1e-5, 'momentum': 0.1})})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("BatchNorm1d"),
            color="#0891b2",
        ),
        Component(
            id="core.nn.BatchNorm2d",
            version=1,
            category="norm",
            label="BatchNorm2d",
            summary="Batch normalisation over [B, C, H, W]",
            inputs=[PortSpec("x", rank="[B, C, H, W]")],
            outputs=["out"],
            params=[
                Param("num_features", "int", minimum=1, description="Channels C", infer_from="x:1"),
                Param("eps", "float", default=1e-5, minimum=0.0, description="Added to the variance"),
                Param("momentum", "float", default=0.1, minimum=0.0, maximum=1.0, description="Running-stat momentum"),
            ],
            rule=_batchnorm((4,), "[B, C, H, W]", "BatchNorm2d"),
            count=lambda p: 2 * p["num_features"],
            member=lambda p: f"nn.BatchNorm2d({p['num_features']}{_kwargs(p, {'eps': 1e-5, 'momentum': 0.1})})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("BatchNorm2d"),
            color="#0891b2",
        ),
        Component(
            id="core.nn.BatchNorm3d",
            version=1,
            category="norm",
            label="BatchNorm3d",
            summary="Batch normalisation over video clips [B, C, T, H, W]",
            inputs=[PortSpec("x", rank="[B, C, T, H, W]")],
            outputs=["out"],
            params=[
                Param("num_features", "int", minimum=1, description="Channels C", infer_from="x:1"),
                Param("eps", "float", default=1e-5, minimum=0.0, description="Added to the variance"),
                Param("momentum", "float", default=0.1, minimum=0.0, maximum=1.0, description="Running-stat momentum"),
            ],
            rule=_batchnorm((5,), "[B, C, T, H, W]", "BatchNorm3d"),
            count=lambda p: 2 * p["num_features"],
            member=lambda p: f"nn.BatchNorm3d({p['num_features']}{_kwargs(p, {'eps': 1e-5, 'momentum': 0.1})})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("BatchNorm3d"),
            color="#0891b2",
        ),
        Component(
            id="core.nn.LayerNorm",
            version=1,
            category="norm",
            label="LayerNorm",
            summary="Layer normalisation over the last dimension",
            inputs=[PortSpec("x", rank="[..., N]")],
            outputs=["out"],
            params=[
                Param("normalized_shape", "int", minimum=1, description="Size of the last dim", infer_from="x:-1"),
                Param("eps", "float", default=1e-5, minimum=0.0, description="Added to the variance"),
            ],
            rule=_last_dim_norm("LayerNorm"),
            count=lambda p: 2 * p["normalized_shape"],
            member=lambda p: f"nn.LayerNorm({p['normalized_shape']}{_kwargs(p, {'eps': 1e-5})})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("LayerNorm"),
            color="#0891b2",
        ),
        Component(
            id="core.nn.RMSNorm",
            version=1,
            category="norm",
            label="RMSNorm",
            summary="Root-mean-square normalisation over the last dimension",
            inputs=[PortSpec("x", rank="[..., N]")],
            outputs=["out"],
            params=[
                Param("normalized_shape", "int", minimum=1, description="Size of the last dim", infer_from="x:-1"),
                Param("eps", "float", default=1e-6, minimum=0.0, description="Added for numerical stability"),
            ],
            rule=_last_dim_norm("RMSNorm"),
            count=lambda p: p["normalized_shape"],
            member=lambda p: f"nn.RMSNorm({p['normalized_shape']}, eps={p['eps']!r})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("RMSNorm"),
            color="#0891b2",
        ),
        Component(
            id="core.nn.GroupNorm",
            version=1,
            category="norm",
            label="GroupNorm",
            summary="Group normalisation over [B, C, ...]",
            inputs=[PortSpec("x", rank="[B, C, ...]")],
            outputs=["out"],
            params=[
                Param("num_groups", "int", default=8, minimum=1, description="Groups the channels are split into"),
                Param("num_channels", "int", minimum=1, description="Channels C", infer_from="x:1"),
                Param("eps", "float", default=1e-5, minimum=0.0, description="Added to the variance"),
            ],
            rule=_groupnorm,
            count=lambda p: 2 * p["num_channels"],
            member=lambda p: f"nn.GroupNorm({p['num_groups']}, {p['num_channels']}{_kwargs(p, {'eps': 1e-5})})",
            call=_call_self,
            checks=[
                (
                    lambda p: p["num_channels"] % p["num_groups"] == 0,
                    "num_channels must be divisible by num_groups",
                    "num_groups",
                )
            ],
            docs_url=TORCH_DOCS.format("GroupNorm"),
            color="#0891b2",
        ),
        # ---- Regularisation ------------------------------------------------------------------------------------
        Component(
            id="core.nn.Dropout",
            version=1,
            category="regularization",
            label="Dropout",
            summary="Randomly zeroes elements with probability p during training",
            inputs=[PortSpec("x")],
            outputs=["out"],
            params=[Param("p", "float", default=0.1, minimum=0.0, maximum=1.0, description="Drop probability")],
            rule=_same,
            member=lambda p: f"nn.Dropout(p={p['p']!r})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("Dropout"),
            color="#94a3b8",
            inline=["p"],
        ),
        # ---- Embedding -----------------------------------------------------------------------------------------
        Component(
            id="core.nn.Embedding",
            version=1,
            category="embedding",
            label="Embedding",
            summary="Lookup table: integer ids [...] → vectors [..., D]",
            inputs=[PortSpec("x", dtype="integral", rank="[...] int64")],
            outputs=["out"],
            params=[
                Param("num_embeddings", "int", minimum=1, description="Vocabulary size", suggested=8000),
                Param("embedding_dim", "int", minimum=1, description="Vector size D", suggested=128),
            ],
            rule=_embedding,
            count=lambda p: p["num_embeddings"] * p["embedding_dim"],
            weight_shape=lambda p: (p["num_embeddings"], p["embedding_dim"]),
            member=lambda p: f"nn.Embedding({p['num_embeddings']}, {p['embedding_dim']})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("Embedding"),
            color="#db2777",
            inline=["embedding_dim"],
        ),
        # ---- Recurrent -----------------------------------------------------------------------------------------
        Component(
            id="core.nn.LSTM",
            version=1,
            category="rnn",
            label="LSTM",
            summary="Long short-term memory over [B, T, F]; outputs the sequence and the final (h, c)",
            inputs=[PortSpec("x", rank="[B, T, F]")],
            outputs=["out", "h_n", "c_n"],
            params=rnn_params(),
            rule=_recurrent("LSTM", True),
            count=_rnn_count(4),
            member=rnn_member("LSTM"),
            call=_call_self,
            docs_url=TORCH_DOCS.format("LSTM"),
            color="#ea580c",
            inline=["hidden_size"],
        ),
        Component(
            id="core.nn.GRU",
            version=1,
            category="rnn",
            label="GRU",
            summary="Gated recurrent unit over [B, T, F]; outputs the sequence and the final h",
            inputs=[PortSpec("x", rank="[B, T, F]")],
            outputs=["out", "h_n"],
            params=rnn_params(),
            rule=_recurrent("GRU", False),
            count=_rnn_count(3),
            member=rnn_member("GRU"),
            call=_call_self,
            docs_url=TORCH_DOCS.format("GRU"),
            color="#ea580c",
            inline=["hidden_size"],
        ),
        Component(
            id="core.nn.RNN",
            version=1,
            category="rnn",
            label="RNN",
            summary="Elman RNN (tanh) over [B, T, F]; outputs the sequence and the final h",
            inputs=[PortSpec("x", rank="[B, T, F]")],
            outputs=["out", "h_n"],
            params=rnn_params(),
            rule=_recurrent("RNN", False),
            count=_rnn_count(1),
            member=rnn_member("RNN"),
            call=_call_self,
            docs_url=TORCH_DOCS.format("RNN"),
            color="#ea580c",
            inline=["hidden_size"],
        ),
        # ---- Attention -----------------------------------------------------------------------------------------
        Component(
            id="core.attn.MultiheadSelfAttention",
            version=1,
            category="attention",
            label="Self-attention",
            summary="Multi-head self-attention over [B, T, E] (query = key = value = x)",
            inputs=[PortSpec("x", rank="[B, T, E]")],
            outputs=["out"],
            params=[
                Param("embed_dim", "int", minimum=1, description="Model width E", infer_from="x:-1"),
                Param("num_heads", "int", default=8, minimum=1, description="Attention heads"),
                Param("dropout", "float", default=0.0, minimum=0.0, maximum=1.0, description="Attention dropout"),
                Param("bias", "bool", default=True, description="Bias in the projections"),
                Param("causal", "bool", default=False, description="Each position sees only itself and earlier ones"),
                Param(
                    "num_kv_heads",
                    "optional_int",
                    default=None,
                    minimum=1,
                    description="Key/value heads for grouped-query attention (empty = num_heads)",
                ),
                Param("rope", "bool", default=False, description="Rotary position embedding on queries and keys"),
                Param("rope_base", "float", default=10000.0, minimum=1.0, description="Rotary frequency base"),
            ],
            rule=_self_attention("embed_dim", "Self-attention"),
            count=_attention_count,
            member=_attention_member,
            call=_call_self,
            checks=[
                (
                    lambda p: p["embed_dim"] % p["num_heads"] == 0,
                    "embed_dim must be divisible by num_heads",
                    "num_heads",
                ),
                (
                    lambda p: p["num_heads"] % _kv_heads(p) == 0,
                    "num_heads must be a multiple of num_kv_heads",
                    "num_kv_heads",
                ),
                (
                    lambda p: not p["rope"] or (p["embed_dim"] // p["num_heads"]) % 2 == 0,
                    "rotary positions need an even head width (embed_dim / num_heads)",
                    "rope",
                ),
            ],
            helpers=("MgirAttention", "MgirMultiheadAttention"),
            optional_helpers={
                "MgirAttention": _attention_helper,
                "MgirMultiheadAttention": lambda p: not _attention_helper(p),
            },
            docs_url=TORCH_DOCS.format("MultiheadAttention"),
            color="#dc2626",
            inline=["num_heads"],
        ),
        Component(
            id="core.attn.TransformerEncoderLayer",
            version=1,
            category="attention",
            label="Transformer encoder layer",
            summary="Self-attention + feed-forward block with residuals and LayerNorm over [B, T, d_model]",
            inputs=[PortSpec("x", rank="[B, T, d_model]")],
            outputs=["out"],
            params=[
                Param("d_model", "int", minimum=1, description="Model width", infer_from="x:-1"),
                Param("nhead", "int", default=8, minimum=1, description="Attention heads"),
                Param("dim_feedforward", "int", default=2048, minimum=1, description="Feed-forward width"),
                Param("dropout", "float", default=0.1, minimum=0.0, maximum=1.0, description="Dropout"),
                Param("activation", "enum", default="gelu", options=["relu", "gelu"], description="FFN activation"),
                Param("norm_first", "bool", default=True, description="Pre-norm (True) or post-norm (False)"),
            ],
            rule=_self_attention("d_model", "Transformer encoder layer"),
            count=lambda p: (
                _mha_count(p["d_model"], True)
                + 2 * p["d_model"] * p["dim_feedforward"]
                + p["dim_feedforward"]
                + p["d_model"]
                + 4 * p["d_model"]
            ),
            member=lambda p: (
                f"MgirTransformerLayer({p['d_model']}, {p['nhead']}"
                f"{_kwargs(p, {'dim_feedforward': 2048, 'dropout': 0.1, 'activation': 'relu', 'norm_first': False})})"
            ),
            call=_call_self,
            checks=[(lambda p: p["d_model"] % p["nhead"] == 0, "d_model must be divisible by nhead", "nhead")],
            helpers=("MgirMultiheadAttention", "MgirTransformerLayer"),
            docs_url=TORCH_DOCS.format("TransformerEncoderLayer"),
            color="#dc2626",
            inline=["nhead"],
        ),
        # ---- Activations ---------------------------------------------------------------------------------------
        _act("ReLU", "ReLU", "max(0, x)"),
        _act(
            "GELU",
            "GELU",
            "Gaussian error linear unit",
            [
                Param(
                    "approximate",
                    "enum",
                    default="none",
                    options=["none", "tanh"],
                    description="Exact, or the tanh approximation (GPT-2)",
                )
            ],
            lambda p: "nn.GELU()" if p["approximate"] == "none" else f"nn.GELU(approximate={p['approximate']!r})",
        ),
        _act("SiLU", "SiLU", "x · sigmoid(x) (swish)"),
        _act("Tanh", "Tanh", "Hyperbolic tangent"),
        _act("Sigmoid", "Sigmoid", "Logistic sigmoid"),
        _act(
            "LeakyReLU",
            "LeakyReLU",
            "ReLU with a small slope for negative inputs",
            [Param("negative_slope", "float", default=0.01, description="Slope for x < 0")],
            member=lambda p: f"nn.LeakyReLU({p['negative_slope']!r})",
        ),
        Component(
            id="core.act.Softmax",
            version=1,
            category="activation",
            label="Softmax",
            summary="Normalises a dimension to probabilities",
            inputs=[PortSpec("x")],
            outputs=["out"],
            params=[Param("dim", "int", default=-1, description="Dimension to normalise")],
            rule=_softmax,
            member=lambda p: f"nn.Softmax(dim={p['dim']})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("Softmax"),
            color="#16a34a",
        ),
        # ---- Tensor ops ----------------------------------------------------------------------------------------
        Component(
            id="core.tensor.Flatten",
            version=1,
            category="tensor",
            label="Flatten",
            summary="Merges dims start_dim..end_dim into one",
            inputs=[PortSpec("x", dtype="any")],
            outputs=["out"],
            params=[
                Param("start_dim", "int", default=1, description="First dim to merge"),
                Param("end_dim", "int", default=-1, description="Last dim to merge"),
            ],
            rule=_flatten,
            member=lambda p: f"nn.Flatten({p['start_dim']}{', ' + str(p['end_dim']) if p['end_dim'] != -1 else ''})",
            call=_call_self,
            docs_url=TORCH_DOCS.format("Flatten"),
            color="#475569",
        ),
        Component(
            id="core.tensor.reshape",
            version=1,
            category="tensor",
            label="Reshape",
            summary="Reshapes each sample; one dim may be -1",
            inputs=[PortSpec("x", dtype="any")],
            outputs=["out"],
            params=[
                Param("shape", "int_list", default=[-1], description="Target shape (per sample if keep_batch)"),
                Param("keep_batch", "bool", default=True, description="Keep the first (batch) dim as it is"),
            ],
            rule=_reshape,
            call=lambda p, ins, ref: (
                f"{ins['x']}.reshape({ins['x']}.shape[0], {', '.join(str(v) for v in p['shape'])})"
                if p["keep_batch"]
                else f"{ins['x']}.reshape({_r(p['shape'])})"
            ),
            color="#475569",
            inline=["shape"],
        ),
        Component(
            id="core.tensor.permute",
            version=1,
            category="tensor",
            label="Permute",
            summary="Reorders dimensions",
            inputs=[PortSpec("x", dtype="any")],
            outputs=["out"],
            params=[Param("dims", "int_list", default=[0, 2, 1], description="New order of the dims")],
            rule=_permute,
            call=lambda p, ins, ref: f"{ins['x']}.permute({', '.join(str(v) for v in p['dims'])})",
            color="#475569",
            inline=["dims"],
        ),
        Component(
            id="core.tensor.mean",
            version=1,
            category="tensor",
            label="Mean",
            summary="Average over one dimension (e.g. pooling over time)",
            inputs=[PortSpec("x")],
            outputs=["out"],
            params=[
                Param("dim", "int", default=1, description="Dimension to average"),
                Param("keepdim", "bool", default=False, description="Keep the reduced dim with size 1"),
            ],
            rule=_mean,
            call=unary_fn("{x}.mean(dim={dim}, keepdim={keepdim})"),
            color="#475569",
            inline=["dim"],
        ),
        Component(
            id="core.tensor.select",
            version=1,
            category="tensor",
            label="Select",
            summary="Takes one index along a dim and drops that dim (e.g. the last time step: dim 1, index -1)",
            inputs=[PortSpec("x", dtype="any")],
            outputs=["out"],
            params=[
                Param("dim", "int", default=1, description="Dimension"),
                Param("index", "int", default=-1, description="Index (negative counts from the end)"),
            ],
            rule=_select,
            call=unary_fn("{x}.select({dim}, {index})"),
            color="#475569",
            inline=["dim", "index"],
        ),
        Component(
            id="core.tensor.narrow",
            version=1,
            category="tensor",
            label="Narrow",
            summary="Keeps a stretch of one dim (e.g. the picture's tokens of a row that also holds a text: dim 1, start, length)",
            inputs=[PortSpec("x", dtype="any")],
            outputs=["out"],
            params=[
                Param("dim", "int", default=1, description="Dimension"),
                Param("start", "int", default=0, minimum=0, description="First index kept"),
                Param("length", "int", default=1, minimum=1, description="How many are kept"),
            ],
            rule=_narrow,
            call=unary_fn("{x}.narrow({dim}, {start}, {length})"),
            color="#475569",
            inline=["start", "length"],
        ),
        # ---- Math ----------------------------------------------------------------------------------------------
        Component(
            id="core.math.add",
            version=1,
            category="math",
            label="Add",
            summary="Element-wise a + b with broadcasting (residual connections)",
            inputs=[PortSpec("a", dtype="any"), PortSpec("b", dtype="any")],
            outputs=["out"],
            params=[],
            rule=_binary("add"),
            call=unary_fn("{a} + {b}"),
            color="#ca8a04",
        ),
        Component(
            id="core.math.mul",
            version=1,
            category="math",
            label="Multiply",
            summary="Element-wise a * b with broadcasting (gating)",
            inputs=[PortSpec("a", dtype="any"), PortSpec("b", dtype="any")],
            outputs=["out"],
            params=[],
            rule=_binary("mul"),
            call=unary_fn("{a} * {b}"),
            color="#ca8a04",
        ),
        Component(
            id="core.math.scale",
            version=1,
            category="math",
            label="Scale",
            summary="Multiplies every element by a fixed number",
            inputs=[PortSpec("x")],
            outputs=["out"],
            params=[Param("factor", "float", default=1.0, description="The number")],
            rule=_same_floating("Scale"),
            call=lambda p, ins, ref: f"{ins['x']} * {p['factor']!r}",
            color="#475569",
            inline=["factor"],
        ),
        Component(
            id="core.math.matmul",
            version=1,
            category="math",
            label="MatMul",
            summary="Matrix product of the last two dims, batch dims broadcast",
            inputs=[PortSpec("a", rank="[..., n, k]"), PortSpec("b", rank="[..., k, m]")],
            outputs=["out"],
            params=[],
            rule=_matmul,
            call=unary_fn("torch.matmul({a}, {b})"),
            color="#ca8a04",
        ),
        Component(
            id="core.math.concat",
            version=1,
            category="math",
            label="Concat",
            summary="Concatenates a and b along a dimension",
            inputs=[PortSpec("a", dtype="any"), PortSpec("b", dtype="any")],
            outputs=["out"],
            params=[Param("dim", "int", default=1, description="Dimension to join along")],
            rule=_concat,
            call=unary_fn("torch.cat([{a}, {b}], dim={dim})"),
            color="#ca8a04",
            inline=["dim"],
        ),
        # ---- Losses (used in objective graphs) ---------------------------------------------------------------------
        Component(
            id="core.loss.CrossEntropy",
            version=1,
            category="loss",
            label="Cross-entropy loss",
            summary="Classification loss: logits [N, C] and class indices [N] → scalar",
            inputs=[PortSpec("pred", rank="[N, classes]"), PortSpec("target", dtype="integral", rank="[N]")],
            outputs=["out"],
            params=[
                Param("label_smoothing", "float", default=0.0, minimum=0, maximum=1, description="Soften targets"),
                _reduction(),
            ],
            rule=_cross_entropy,
            member=_loss_member("CrossEntropyLoss", {"label_smoothing": 0.0, "reduction": "mean"}),
            call=_loss_call,
            docs_url="https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html",
            color="#be123c",
        ),
        Component(
            id="core.loss.MSE",
            version=1,
            category="loss",
            label="MSE loss",
            summary="Regression loss: mean squared error of same-shaped pred and target",
            inputs=[PortSpec("pred"), PortSpec("target")],
            outputs=["out"],
            params=[_reduction()],
            rule=_same_shape_loss("MSE"),
            member=_loss_member("MSELoss", {"reduction": "mean"}),
            call=_loss_call,
            docs_url="https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html",
            color="#be123c",
        ),
        Component(
            id="core.loss.L1",
            version=1,
            category="loss",
            label="L1 loss",
            summary="Regression loss: mean absolute error, less sensitive to outliers",
            inputs=[PortSpec("pred"), PortSpec("target")],
            outputs=["out"],
            params=[_reduction()],
            rule=_same_shape_loss("L1"),
            member=_loss_member("L1Loss", {"reduction": "mean"}),
            call=_loss_call,
            docs_url="https://pytorch.org/docs/stable/generated/torch.nn.L1Loss.html",
            color="#be123c",
        ),
        Component(
            id="core.loss.Huber",
            version=1,
            category="loss",
            label="Huber loss",
            summary="Squared error near zero, absolute error beyond delta",
            inputs=[PortSpec("pred"), PortSpec("target")],
            outputs=["out"],
            params=[
                Param("delta", "float", default=1.0, minimum=0.0001, description="Where it switches to L1"),
                _reduction(),
            ],
            rule=_same_shape_loss("Huber"),
            member=_loss_member("HuberLoss", {"delta": 1.0, "reduction": "mean"}),
            call=_loss_call,
            docs_url="https://pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html",
            color="#be123c",
        ),
        Component(
            id="core.loss.BCEWithLogits",
            version=1,
            category="loss",
            label="Binary cross-entropy (logits)",
            summary="Binary or multi-label loss on raw logits and 0/1 float targets of the same shape",
            inputs=[PortSpec("pred"), PortSpec("target")],
            outputs=["out"],
            params=[_reduction()],
            rule=_same_shape_loss("Binary cross-entropy"),
            member=_loss_member("BCEWithLogitsLoss", {"reduction": "mean"}),
            call=_loss_call,
            docs_url="https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html",
            color="#be123c",
        ),
    ]


CATEGORIES = [
    {"id": "mlp", "label": "MLP", "icon": "dense"},
    {"id": "cnn", "label": "Convolution", "icon": "convolution"},
    {"id": "rnn", "label": "Recurrent", "icon": "recurrent"},
    {"id": "attention", "label": "Attention", "icon": "attention"},
    {"id": "embedding", "label": "Embedding", "icon": "embedding"},
    {"id": "norm", "label": "Normalisation", "icon": "normalise"},
    {"id": "activation", "label": "Activations", "icon": "activation"},
    {"id": "regularization", "label": "Regularisation", "icon": "dropout"},
    {"id": "tensor", "label": "Tensor ops", "icon": "reshape"},
    {"id": "math", "label": "Math", "icon": "math"},
    {"id": "loss", "label": "Losses (objective graphs)", "icon": "target"},
]

# The palette groups categories by their role in a model, in this order. A category (also a pack's or a plugin's) not
# listed here falls into "Other", so a new category needs no change in the screen.
GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Layers", ("mlp", "cnn", "rnn", "attention", "embedding", "ssm", "graph", "vision")),
    ("Normalisation & regularisation", ("norm", "regularization")),
    ("Activations", ("activation",)),
    ("Tensor & math", ("tensor", "math")),
    ("Losses & metrics", ("loss", "metric")),
    ("Generative & specialised", ("generative", "flow", "pointcloud")),
    ("Classical ML", ("estimator",)),
    ("External & custom", ("external",)),
]
OTHER_GROUP = "Other"
DEFAULT_ICON = "components"


def group_of(category: str) -> str:
    return next((name for name, ids in GROUPS if category in ids), OTHER_GROUP)


def icon_of(category: str) -> str:
    """The icon of a category's components; a general one for a category without its own (a project's custom ones)."""
    return next((c["icon"] for c in CATEGORIES if c["id"] == category and c.get("icon")), DEFAULT_ICON)


COMPONENTS: dict[str, Component] = {c.ref: c for c in _build()}


def register(components: list[Component], categories: list[dict[str, str]]) -> None:
    """Add a component pack (``component_packs`` registers itself when the package is imported)."""
    CATEGORIES.extend(c for c in categories if c not in CATEGORIES)
    for c in components:
        if c.ref in COMPONENTS:
            raise ValueError(f"Component {c.ref} is registered twice")
        COMPONENTS[c.ref] = c


# Components of one project (its registered custom components, ISS-0123), in scope for the current context only.
_SCOPED: ContextVar[dict[str, Component] | None] = ContextVar("mgir_scoped_components", default=None)


@contextmanager
def scoped_components(found: Iterable[Component]) -> Iterator[None]:
    """Make ``found`` resolvable by ``get_component`` inside the block (this thread or task only)."""
    token = _SCOPED.set({**(_SCOPED.get() or {}), **{c.ref: c for c in found}})
    try:
        yield
    finally:
        _SCOPED.reset(token)


def get_component(op: str) -> Component | None:
    """Resolve ``core.nn.Conv2d@1``; a missing version means the latest."""
    scoped = _SCOPED.get() or {}
    if op in COMPONENTS:
        return COMPONENTS[op]
    if op in scoped:
        return scoped[op]
    if "@" not in op:
        matches = [c for c in (*COMPONENTS.values(), *scoped.values()) if c.id == op]
        return max(matches, key=lambda c: c.version) if matches else None
    return None


def catalog() -> dict[str, Any]:
    return {
        "library": "mgir-core",
        "groups": [name for name, _ in GROUPS] + [OTHER_GROUP],
        "categories": [{**c, "group": group_of(c["id"])} for c in CATEGORIES],
        "components": [c.manifest() for c in COMPONENTS.values()],
        "dtypes": sorted(FLOATING | INTEGRAL | {"bool"}),
    }
