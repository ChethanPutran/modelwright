"""Opaque ``external`` nodes: a part of a graph that the component library cannot show (d09 §9, d12 §6).

They come from two places: a model imported from a library (an attention block of a Hugging Face model becomes one
external node, ISS-0109) and edited generated code that has no graph form (a custom-code region, ISS-0125). An
external node can be moved, connected and replaced, but not edited inside.

The node keeps what is known about the original:

- ``parameters``: its weight count, so the graph's totals stay right;
- ``out_shape`` and ``out_dtype``: the output type observed when the model was built (``-1`` stands for the batch
  symbol ``B`` and ``-2`` for the sequence symbol ``T``), so shape inference can continue after it; an empty shape
  means unknown, and nodes after it are not checked.

The node's display label names the original class or code region; ``x-external`` on the node holds the details. Code
generation lowers it to ``MgirExternal``, a module that raises a clear error when run: there is no PyTorch source for
it here, so a graph with external nodes can be edited and validated but not trained until they are replaced.
"""

from __future__ import annotations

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
from backend.core.engines.model_studio.shapes import DTYPES, ShapeEnv, ShapeError, TensorType

CATEGORY = {"id": "external", "label": "External (imported or custom code)", "icon": "plugins"}
MAX_INPUTS = 4
BATCH_MARK = -1
SEQUENCE_MARK = -2
SYMBOL_MARKS = {BATCH_MARK: "B", SEQUENCE_MARK: "T"}
HELPER = "MgirExternal"
EXTRA_KEY = "x-external"

HELPERS[HELPER] = '''class MgirExternal(nn.Module):
    """An external node (imported library module or custom code) that has no PyTorch source in this file."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            f"Node {self.name} is an external node without PyTorch code; replace it with library components"
        )'''


def input_ports(count: int) -> list[str]:
    """Port names of an external node with ``count`` inputs: ``x`` alone, else ``x1`` .. ``xN``."""
    return ["x"] if count == 1 else [f"x{i}" for i in range(1, count + 1)]


def component_id(count: int) -> str:
    """The component reference for an external node with ``count`` inputs (1 to ``MAX_INPUTS``)."""
    if not 1 <= count <= MAX_INPUTS:
        raise ValueError(f"External nodes take 1 to {MAX_INPUTS} inputs, not {count}")
    return "core.external.Module@1" if count == 1 else f"core.external.Module{count}@1"


def is_external(op: str) -> bool:
    """Whether an MGIR op is an external node."""
    return op.split("@", 1)[0].startswith("core.external.")


def _rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    shape = p.get("out_shape") or []
    if not shape:
        return {}  # unknown: nodes after it are not checked
    dims = []
    for value in shape:
        if value in SYMBOL_MARKS:
            dims.append(env.symbol(SYMBOL_MARKS[value]))
        elif isinstance(value, int) and value > 0:
            dims.append(env.dim(value))
        else:
            raise ShapeError("E-SHAPE-001", f"Invalid recorded output dimension {value!r}")
    return {"out": TensorType(str(p.get("out_dtype") or "float32"), tuple(dims))}


def _member(p: Params) -> str:
    return f'{HELPER}("{p.get("parameters", 0)} weights")'


def _call(ports: list[str]) -> Any:
    def call(p: Params, ins: dict[str, str], ref: str) -> str:
        return f"{ref}({', '.join(ins[name] for name in ports)})"

    return call


def _component(count: int) -> Component:
    ports = input_ports(count)
    ref = component_id(count)
    return Component(
        id=ref.split("@", 1)[0],
        version=1,
        category=CATEGORY["id"],
        label="External module" if count == 1 else f"External module ({count} inputs)",
        summary="A part imported from a library or kept as custom code: move, connect or replace it, not edit inside",
        inputs=[PortSpec(name, dtype="any") for name in ports],
        outputs=["out"],
        params=[
            Param("parameters", "int", default=0, minimum=0, description="Weights inside (for the totals)"),
            Param("out_shape", "int_list", default=[], description="Recorded output shape; -1 = B, -2 = T"),
            Param("out_dtype", "enum", default="float32", options=list(DTYPES), description="Recorded output dtype"),
        ],
        rule=_rule,
        count=lambda p: int(p.get("parameters") or 0),
        member=_member,
        call=_call(ports),
        helpers=(HELPER,),
        color="#8E8E93",
    )


def components() -> list[Component]:
    """External components for 1 to ``MAX_INPUTS`` inputs."""
    return [_component(n) for n in range(1, MAX_INPUTS + 1)]


if component_id(1) not in COMPONENTS:
    register(components(), [CATEGORY])
