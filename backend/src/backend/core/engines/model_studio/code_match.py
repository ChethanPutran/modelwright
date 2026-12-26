"""Match one edited line of generated code against a component's code template (the reverse of codegen).

A component renders two pieces of code: a member (``nn.Linear(16, 5)``, in ``__init__``) and a call
(``self.fc(x)``, in ``forward``). Both are rendered here with placeholder names for the inputs and compared with the
edited code as syntax trees:

- a placeholder matches any variable name and records which variable feeds which input port;
- a literal (a number, a string, a tuple of numbers, ``-1``) may differ: the parameter it came from is found by
  value, keyword name or position, and takes the edited value;
- everything else must be identical.

The new parameters are then rendered again and must reproduce the edited code exactly; otherwise there is no match
and the caller keeps the code as a custom region. Nothing is ever evaluated beyond ``ast.literal_eval`` of literals.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

from backend.core.engines.model_studio.components import COMPONENTS, Component

PLACEHOLDER = "__mw_in_{}__"
MISSING = object()
_DUMMY = {"int": 1, "float": 0.5, "bool": True, "int_or_pair": 1, "padding": 0, "int_list": [], "optional_int": None, "text": "", "json": {}}


def parse_expr(text: str) -> ast.expr | None:
    """The expression of ``text``, or None when it is not one expression."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return None
    return tree.body


def same(a: ast.AST | None, b: ast.AST | None) -> bool:
    """Whether two trees are the same code (positions ignored)."""
    if a is None or b is None:
        return a is b
    return ast.dump(a) == ast.dump(b)


def resolved(component: Component, params: dict[str, Any]) -> dict[str, Any]:
    """Every parameter with a value: the given one, else the default, else a stand-in (only used for matching)."""
    out = dict(params)
    for p in component.params:
        if p.name not in out:
            if not p.required:
                out[p.name] = p.default
            elif p.suggested is not None:
                out[p.name] = p.suggested
            else:
                out[p.name] = (p.options[0] if p.options else None) if p.kind == "enum" else _DUMMY.get(p.kind)
    return out


def _norm(value: Any) -> Any:
    """Tuples as lists, and a list of equal numbers as the number (``(3, 3)`` is ``3``), as codegen compacts them."""
    if isinstance(value, tuple | list):
        items = [_norm(v) for v in value]
        if items and all(not isinstance(v, list) and v == items[0] for v in items):
            return items[0]
        return items
    return value


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return MISSING


@dataclass
class _Walk:
    captures: dict[str, str] = field(default_factory=dict)  # placeholder -> edited variable name
    leaves: list[tuple[str | None, Any, Any]] = field(default_factory=list)  # (keyword, template value, edited value)

    def match(self, t: ast.AST, e: ast.AST, keyword: str | None = None) -> bool:
        if isinstance(t, ast.Name) and t.id.startswith("__mw_in_"):
            if not isinstance(e, ast.Name) or self.captures.get(t.id, e.id) != e.id:
                return False
            self.captures[t.id] = e.id
            return True
        tv, ev = _literal(t), _literal(e)
        if tv is not MISSING and ev is not MISSING and not isinstance(t, ast.Name):
            if _norm(tv) != _norm(ev):
                self.leaves.append((keyword, tv, ev))
            return True
        if type(t) is not type(e):
            return False
        if isinstance(t, ast.Call) and isinstance(e, ast.Call):
            return self._call(t, e)
        for name in t._fields:
            if name == "ctx":
                continue
            a, b = getattr(t, name, None), getattr(e, name, None)
            if isinstance(a, list) and isinstance(b, list):
                if len(a) != len(b) or not all(self.match(x, y) for x, y in zip(a, b, strict=True)):
                    return False
            elif isinstance(a, ast.AST) and isinstance(b, ast.AST):
                if not self.match(a, b):
                    return False
            elif a != b:
                return False
        return True

    def _call(self, t: ast.Call, e: ast.Call) -> bool:
        if not self.match(t.func, e.func) or len(t.args) != len(e.args):
            return False
        if not all(self.match(a, b) for a, b in zip(t.args, e.args, strict=True)):
            return False
        tk = {k.arg: k.value for k in t.keywords}
        ek = {k.arg: k.value for k in e.keywords}
        if None in tk or None in ek:  # **kwargs
            return False
        for name in dict.fromkeys([*tk, *ek]):
            if name in tk and name in ek:
                if not self.match(tk[name], ek[name], keyword=name):
                    return False
            else:
                value = _literal(ek[name]) if name in ek else MISSING
                if name in ek and value is MISSING:
                    return False
                self.leaves.append((name, MISSING if name not in tk else _literal(tk[name]), value))
        return True


def _params_from_leaves(
    component: Component, base: dict[str, Any], leaves: list[tuple[str | None, Any, Any]]
) -> dict[str, Any] | None:
    names = [p.name for p in component.params]
    defaults = {p.name: p.default for p in component.params if not p.required}
    out = dict(base)
    used: set[str] = set()
    for keyword, before, after in leaves:
        if keyword in names:
            name: str | None = keyword
        else:
            name = next((n for n in names if n not in used and _norm(base.get(n)) == _norm(before)), None)
        if name is None:
            return None  # a literal of the template itself changed (batch_first=True): not this component
        used.add(name)
        if after is MISSING:
            if name not in defaults:
                return None
            out[name] = defaults[name]
        else:
            out[name] = _norm(after) if isinstance(after, tuple | list) else after
    return out


def _render(component: Component, params: dict[str, Any], node_id: str) -> tuple[ast.expr | None, ast.expr | None]:
    ins = {p.name: PLACEHOLDER.format(i) for i, p in enumerate(component.inputs)}
    try:
        member = parse_expr(component.member(params)) if component.member else None
        call = parse_expr(component.call(params, ins, f"self.{node_id}")) if component.call else None
    except (KeyError, TypeError, ValueError, IndexError):
        return None, None
    return member, call


@dataclass
class Match:
    """A component that reproduces the edited code: its parameters and the variable feeding each input port."""

    component: Component
    params: dict[str, Any]
    inputs: dict[str, str]  # port -> edited variable name


def match(
    component: Component, params: dict[str, Any], node_id: str, member: ast.expr | None, call: ast.expr
) -> Match | None:
    """Whether ``component`` (starting from ``params``) renders exactly ``member`` and ``call``."""
    if component.call is None or (component.member is None) != (member is None):
        return None
    base = resolved(component, params)
    t_member, t_call = _render(component, base, node_id)
    if t_call is None:
        return None
    walk = _Walk()
    if member is not None and (t_member is None or not walk.match(t_member, member)):
        return None
    if not walk.match(t_call, call):
        return None
    found = _params_from_leaves(component, base, walk.leaves)
    if found is None:
        return None
    r_member, r_call = _render(component, found, node_id)
    check = _Walk()
    if r_call is None or not check.match(r_call, call) or check.leaves:
        return None
    if member is not None and (r_member is None or not same(r_member, member)):
        return None
    ports = {PLACEHOLDER.format(i): p.name for i, p in enumerate(component.inputs)}
    if set(check.captures) != set(ports):
        return None
    kept = {
        k: v for k, v in found.items() if k in params or k not in _defaults(component) or v != _defaults(component)[k]
    }
    return Match(component, kept, {ports[ph]: var for ph, var in check.captures.items()})


def _defaults(component: Component) -> dict[str, Any]:
    return {p.name: p.default for p in component.params if not p.required}


def find(
    node_id: str,
    member: ast.expr | None,
    call: ast.expr,
    prefer: Component | None = None,
    prefer_params: dict[str, Any] | None = None,
) -> Match | None:
    """The component that renders the edited code: ``prefer`` with its parameters first (the node's current
    component), then every library component from its defaults. External nodes never match: they have no code."""
    if prefer is not None:
        found = match(prefer, prefer_params or {}, node_id, member, call)
        if found is not None:
            return found
    for component in COMPONENTS.values():
        if component is prefer or component.id.startswith("core.external."):
            continue
        found = match(component, {}, node_id, member, call)
        if found is not None:
            return found
    return None
