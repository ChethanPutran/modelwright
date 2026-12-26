"""MGIR → readable PyTorch (d12 §3-4), one-way for the MVP.

Generation is deterministic: nodes are emitted in the validator's topological order (ties broken by the order of the
definition's node list), every node becomes a member named after its id and a local variable of the same name, and
the header carries the content hash and the generator version but no timestamp.

Deviation from d12 for slice 1: code is emitted from string templates and checked with ``ast.parse`` instead of being
built with libcst and run through ruff (ISS-0035). Parameter values are inlined as literals.
"""

from __future__ import annotations

import ast
import json
import re
from importlib import metadata
from typing import Any

from backend.core.engines.model_studio.component_packs import HELPERS, TIE_HELPER
from backend.core.engines.model_studio.config import GENERATOR_VERSION
from backend.core.engines.model_studio.mgir import content_hash
from backend.core.engines.model_studio.validator import GRAPH_IN, SUBGRAPH_CATEGORY, Analysis, Endpoint


class CodegenError(ValueError):
    """The graph has errors, so no code can be generated."""


def class_name(name: str) -> str:
    parts = [p for p in re.split(r"[^0-9A-Za-z]+", name) if p]
    candidate = "".join(p[:1].upper() + p[1:] for p in parts) or "Model"
    return candidate if candidate[0].isalpha() else f"Model{candidate}"


def _var(a: Analysis, ep: Endpoint) -> str:
    if ep.node == GRAPH_IN:
        return ep.port
    comp = a.components[ep.node]
    return ep.node if len(comp.outputs) == 1 else f"{ep.node}_{ep.port}"


def generate(a: Analysis, factory: str = "build_model") -> dict[str, Any]:
    """Return ``{"files": {"model.py": source}, "class_name", "content_hash", "code_map"}``.

    Each distinct (definition, arguments) pair used by a subgraph instance becomes its own ``nn.Module`` class,
    emitted before the classes that use it. ``factory`` names the module-level function that builds the class
    (``build_objective`` for an objective graph).
    """
    if a.errors or a.definition is None:
        raise CodegenError(f"The graph has {len(a.errors)} error(s); fix them before generating code")
    from backend.core.engines.model_studio import estimators  # lazy: estimators imports this module

    if any(c.category == estimators.CATEGORY for c in a.components.values()):
        return estimators.generate(a, factory)  # scikit-learn code, not PyTorch
    cls = class_name(a.package.name if a.definition_name == a.package.main_definition()[0] else a.definition_name)
    digest = content_hash(a.package)
    header = [
        f'"""Generated from MGIR package "{a.package.name}" ({digest[:19]}…, generator {GENERATOR_VERSION}).',
        "",
        "Edit the graph in Model Studio and regenerate; edits to this file are not synced back yet.",
        '"""',
        "",
        "import torch",
        "from torch import nn",
        "",
        "",
    ]
    helpers = _helpers(a)
    emitter = _Emitter(reserved={cls, *HELPERS, *helpers})
    main, code_map = emitter.class_lines(a, cls)
    lines = list(header)
    for name in sorted(helpers):
        lines += [*helpers[name].splitlines(), "", ""]
    for block in emitter.blocks:
        lines += [*block, "", ""]
    offset = len(lines)
    lines += main
    code_map = {node: {k: v + offset + 1 for k, v in where.items()} for node, where in code_map.items()}
    lines += [
        "",
        "",
        f"def {factory}() -> nn.Module:",
        f'    """Build "{a.package.name}" ({a.definition_name})."""',
        f"    return {cls}()",
        "",
    ]
    source = "\n".join(lines)
    try:
        ast.parse(source)
    except SyntaxError as exc:  # a template bug, not a user error
        raise CodegenError(f"Generated code is not valid Python (line {exc.lineno}): {exc.msg}") from exc
    return {
        "files": {"model.py": source},
        "class_name": cls,
        "content_hash": digest,
        "generator_version": GENERATOR_VERSION,
        "torch_version": _torch_version(),
        "code_map": code_map,
    }


def _torch_version() -> str | None:
    """The PyTorch the code targets, as "2.5" (the code view's header); None when torch is not installed."""
    try:
        return ".".join(metadata.version("torch").split("+")[0].split(".")[:2])
    except metadata.PackageNotFoundError:
        return None


def _helpers(a: Analysis) -> dict[str, str]:
    """Helper modules (component packs, custom components' classes) used by the definition and its subgraphs."""
    used = {
        h: comp.helper_sources.get(h) or HELPERS[h]
        for node, comp in a.components.items()
        for h in comp.helpers
        if node not in a.params or h not in comp.optional_helpers or comp.optional_helpers[h](a.params[node])
    }
    if a.ties:
        used[TIE_HELPER] = HELPERS[TIE_HELPER]
    for inner in a.subgraphs.values():
        used |= _helpers(inner)
    return used


class _Emitter:
    def __init__(self, reserved: set[str]) -> None:
        self.classes: dict[tuple[str, str], str] = {}  # (definition, arguments) -> class name
        self.taken = set(reserved)
        self.blocks: list[list[str]] = []  # subgraph classes, dependencies first

    def subgraph_class(self, a: Analysis, node_id: str) -> str:
        definition = a.definition_of[node_id]
        key = (definition, json.dumps(_jsonable(a.params[node_id]), sort_keys=True, default=str))
        if key not in self.classes:
            base = class_name(definition)
            name, i = base, 2
            while name in self.taken:
                name, i = f"{base}{i}", i + 1
            self.taken.add(name)
            self.classes[key] = name
            lines, _ = self.class_lines(a.subgraphs[node_id], name)
            self.blocks.append(lines)
        return self.classes[key]

    def class_lines(self, a: Analysis, cls: str) -> tuple[list[str], dict[str, dict[str, int]]]:
        """Lines of one class; code-map values are 0-based indexes into these lines."""
        definition = a.definition
        assert definition is not None
        lines = [f"class {cls}(nn.Module):"]
        doc = definition.doc.strip().replace('"""', "'''")
        if doc:
            lines.append(f'    """{doc}"""')
            lines.append("")
        lines += ["    def __init__(self) -> None:", "        super().__init__()"]
        code_map: dict[str, dict[str, int]] = {}
        has_member = False
        for node in a.order:
            comp = a.components[node.id]
            if comp.category == SUBGRAPH_CATEGORY:
                member = f"{self.subgraph_class(a, node.id)}()"
            elif comp.member is not None:
                member = comp.member(a.params[node.id])
            else:
                continue
            code_map[node.id] = {"init_line": len(lines)}
            lines.append(f"        self.{node.id} = {member}")
            has_member = True
        if not has_member:
            lines.append("        # No layers with parameters: forward uses tensor operations only.")
        if a.ties:
            ties = {f"{node}.weight": f"{source}.weight" for node, source in a.ties.items()}
            lines.append(f"        mgir_tie_weights(self, {ties!r})")

        args = ", ".join(f"{p.name}: torch.Tensor" for p in definition.inputs)
        returns = (
            "torch.Tensor"
            if len(definition.outputs) == 1
            else ("tuple[" + ", ".join("torch.Tensor" for _ in definition.outputs) + "]")
        )
        lines += ["", f"    def forward(self, {args}) -> {returns}:"]
        for node in a.order:
            comp = a.components[node.id]
            sources = a.inputs_of.get(node.id, {})
            ins = {port.name: _var(a, sources[port.name]) if port.name in sources else "None" for port in comp.inputs}
            if comp.category == SUBGRAPH_CATEGORY:
                call = f"self.{node.id}({', '.join(ins[p.name] for p in comp.inputs)})"
            else:
                call = comp.call(a.params[node.id], ins, f"self.{node.id}") if comp.call else ""
            if len(comp.outputs) == 1:
                target = node.id
            else:
                names = [f"{node.id}_{p}" if (node.id, p) in a.used_outputs else "_" for p in comp.outputs]
                target = _unpack(comp.id, names)
            code_map.setdefault(node.id, {})["forward_line"] = len(lines)
            lines.append(f"        {target} = {call}")
        results = [_var(a, a.output_sources[p.name]) for p in definition.outputs]
        lines.append(f"        return {', '.join(results)}")
        return lines, code_map


def _jsonable(params: dict[str, Any]) -> dict[str, Any]:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}


def _unpack(component_id: str, names: list[str]) -> str:
    """LSTM returns (out, (h_n, c_n)); GRU and RNN return (out, h_n)."""
    if component_id == "core.nn.LSTM":
        return f"{names[0]}, ({names[1]}, {names[2]})"
    return ", ".join(names)
