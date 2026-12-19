"""Registered custom components as graph components (ISS-0123, d21).

``lower(record)`` turns a registered custom component of a project into a ``Component``, so the validator, code
generation, dry-run and trainer accept a node whose ``op`` is its ``ref`` (``custom.<Name>@<version>``):

- **params**: the component's typed parameters (``int``, ``float``, ``bool``; a ``str`` parameter is fixed at its
  registered default, an enum with one option);
- **ports**: its input ports (any dtype) and output ports;
- **shape rule**: the declarative rule, evaluated over the graph's symbolic dimensions (``sympy``) with the same safe
  expression evaluator the API uses for the test. Arithmetic (``+ - * // %``) stays symbolic; a rule that compares or
  branches on a dimension (``min``, ``max``, ``if``) cannot be decided symbolically and is evaluated at the dimensions'
  example values instead (an error names the dimension when there is none);
- **parameter count**: measured by the registration test, at the parameter values the test used;
- **lowering**: the class source is copied into the generated ``model.py`` (like a component-pack helper), so the file
  stays self-contained; a node becomes ``self.<id> = <Name>(<params>)`` and a call in ``forward``.

Custom components are scoped to one project: callers that know the project put them in scope with
``components.scoped_components(lower_registered(records))`` around the analysis. Running the generated code goes
through ``custom_components.check_execution`` (see ``check_graph_execution``).
"""

from __future__ import annotations

from typing import Any

import sympy as sp
from sympy.logic.boolalg import Boolean

from backend.core.engines.model_studio.components import Component, Inputs, Param, Params, PortSpec
from backend.core.engines.model_studio.custom_components import (
    CONTAINER,
    CUSTOM_PREFIX,
    CustomCodeDisabledError,
    check_execution,
    parse_rule,
    port_dims,
    source_of,
)
from backend.core.engines.model_studio.expressions import ExpressionError, evaluate
from backend.core.engines.model_studio.shapes import FLOATING, ShapeEnv, ShapeError, TensorType

COLOR = "#B45309"
OUTPUTS_HELPER = "mgir_custom_outputs"
OUTPUTS_SOURCE = f'''def {OUTPUTS_HELPER}(result, ports):
    """A custom component's outputs in port order (its forward may return a tuple or a dict)."""
    if isinstance(result, dict):
        return tuple(result[port] for port in ports)
    return tuple(result)'''
_PARAM_KINDS = {"int": "int", "float": "float", "bool": "bool"}
_UNDECIDABLE = (TypeError, ExpressionError, ValueError, AttributeError)


def is_custom(op: str) -> bool:
    """Whether an MGIR op names a custom component."""
    return op.startswith(CUSTOM_PREFIX)


def custom_ops(package: Any) -> set[str]:
    """The custom component refs used anywhere in a package (main model, subgraphs, submodels)."""
    return {node.op for d in package.definitions.values() for node in d.nodes if is_custom(node.op)}


def check_graph_execution(mode: str, isolation: str, auth_on: bool, in_process: bool) -> None:
    """The execution policy for a graph with custom components.

    A dry-run runs the generated module through the test runner at the ``CUSTOM_CODE_ISOLATION`` tier, so the test's
    rule applies unchanged. Training runs the module in the training process, which is neither the T0 child process
    nor the T1 container: it is allowed only where the operator chose the process tier and authentication is off
    (the single trusted user of d17 §4.4)."""
    check_execution(mode, isolation, auth_on)
    if in_process and isolation == CONTAINER:
        raise CustomCodeDisabledError(
            "This server runs custom code only in a hardened container (CUSTOM_CODE_ISOLATION=container), and training "
            "a graph runs its code in the training process; graphs with custom components cannot be trained here yet "
            "(ISS-0123)."
        )


def _param(p: dict[str, Any]) -> Param:
    default = p.get("default")
    kind = p.get("type", "int")
    if kind == "str":
        return Param(p["name"], "enum", default=default, options=[str(default)], description="fixed at registration")
    param = Param(p["name"], _PARAM_KINDS[kind], description=f"{kind} parameter of the custom component")
    if default is not None:
        param.default = default
    else:
        param.suggested = False if kind == "bool" else 1
    return param


def _rule_for(record: dict[str, Any]) -> Any:
    inputs = [p for p in record["ports"] if p["direction"] == "in"]
    outputs = [p["name"] for p in record["ports"] if p["direction"] == "out"]
    rule = parse_rule(record["shape_rule"], outputs)

    def bind(env: ShapeEnv, params: Params, given: Inputs, concrete: bool) -> dict[str, Any]:
        names: dict[str, Any] = dict(params)
        for port in inputs:
            t = given[port["name"]]
            dims = port_dims(port["shape"], f"Port '{port['name']}'")
            if len(dims) != t.rank:
                raise ShapeError(
                    "E-SHAPE-002",
                    f"Input '{port['name']}' has rank {t.rank}; {record['name']} declares {port['shape']}",
                    port=port["name"],
                )
            values: list[Any] = []
            for symbol, dim in zip(dims, t.shape, strict=True):
                value: Any = dim
                if concrete:
                    value = env.concrete(dim)
                    if value is None:
                        raise ShapeError(
                            "E-SHAPE-001",
                            f"{record['name']}'s shape rule compares sizes, so it needs an example value for {dim} "
                            f"(input '{port['name']}'); set one for the symbol",
                            port=port["name"],
                        )
                if symbol.isdigit():
                    if (
                        env.equal(sp.Integer(int(symbol)), sp.sympify(value), f"{record['name']}.{port['name']}")
                        is False
                    ):
                        raise ShapeError(
                            "E-SHAPE-002",
                            f"Input '{port['name']}' needs size {symbol} where it has {value}",
                            port=port["name"],
                        )
                elif symbol in names:
                    if env.equal(sp.sympify(names[symbol]), sp.sympify(value), f"{record['name']}.{symbol}") is False:
                        raise ShapeError(
                            "E-SHAPE-002",
                            f"Symbol {symbol} of {record['name']} is {names[symbol]} in one input and {value} in another",
                            port=port["name"],
                        )
                else:
                    names[symbol] = value
                values.append(value)
            names[port["name"]] = values
        return names

    def shape(env: ShapeEnv, params: Params, given: Inputs) -> dict[str, TensorType]:
        first = given[inputs[0]["name"]].dtype
        dtype = first if first in FLOATING else "float32"
        result: dict[str, TensorType] = {}
        for port, expression in rule.items():
            try:  # symbolic first
                value = evaluate(expression, bind(env, params, given, concrete=False))
                dims = [sp.sympify(d) for d in value] if isinstance(value, list) else None
                if dims is None or any(isinstance(d, Boolean) for d in dims):
                    raise TypeError("not a list of sizes")
            except _UNDECIDABLE:  # a comparison on a symbol: decide it at the example values
                try:
                    value = evaluate(expression, bind(env, params, given, concrete=True))
                except ExpressionError as exc:
                    raise ShapeError("E-SHAPE-001", f"{record['name']}'s shape rule for '{port}': {exc}") from exc
                if not isinstance(value, list) or not all(
                    isinstance(d, int) and not isinstance(d, bool) for d in value
                ):
                    raise ShapeError(
                        "E-SHAPE-001", f"{record['name']}'s shape rule for '{port}' gives {value!r}, not sizes"
                    ) from None
                dims = [sp.Integer(d) for d in value]
            if any(d.is_integer is False or (d.is_number and d < 1) for d in dims):
                raise ShapeError("E-SHAPE-001", f"{record['name']}'s shape rule for '{port}' gives {dims}, not sizes")
            result[port] = TensorType(dtype, tuple(dims))
        return result

    return shape


def lower(record: dict[str, Any]) -> Component:
    """The graph component of one registered custom component."""
    if record.get("status") != "registered" or not record.get("ref"):
        raise ValueError(f"Custom component {record.get('name')} is not registered")
    name = record["name"]
    inputs = [p["name"] for p in record["ports"] if p["direction"] == "in"]
    outputs = [p["name"] for p in record["ports"] if p["direction"] == "out"]
    params = [_param(p) for p in record["params"]]
    tested = int((record.get("last_test") or {}).get("parameters") or 0)
    ref_id, version = record["ref"].split("@", 1)

    def member(p: Params) -> str:
        return f"{name}({', '.join(f'{k}={v!r}' for k, v in p.items())})"

    def call(p: Params, ins: dict[str, str], ref: str) -> str:
        text = f"{ref}({', '.join(ins[port] for port in inputs)})"
        return text if len(outputs) == 1 else f"{OUTPUTS_HELPER}({text}, {tuple(outputs)!r})"

    port_shapes = {p["name"]: p["shape"] for p in record["ports"]}
    return Component(
        id=ref_id,
        version=int(version),
        category=record["category"],
        label=name,
        summary=f"Custom component (registered, version {version})",
        inputs=[PortSpec(port, dtype="any", rank=port_shapes[port]) for port in inputs],
        outputs=outputs,
        params=params,
        rule=_rule_for(record),
        count=lambda p: tested,
        member=member,
        call=call,
        color=COLOR,
        helpers=(name, OUTPUTS_HELPER) if len(outputs) > 1 else (name,),
        helper_sources={name: source_of(record).rstrip(), OUTPUTS_HELPER: OUTPUTS_SOURCE},
    )


def lower_registered(records: list[dict[str, Any]]) -> list[Component]:
    """The graph components of a project's registered custom components (drafts are skipped)."""
    return [lower(r) for r in records if r.get("status") == "registered" and r.get("ref")]


def manifest(component: Component) -> dict[str, Any]:
    """The palette entry of a lowered custom component."""
    return {**component.manifest(), "source": "custom", "usable_in_graphs": True}
