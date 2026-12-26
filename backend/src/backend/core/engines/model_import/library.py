"""Library-backed nodes on the import side (D2): record how each module was constructed, and say whether a recorded
call can be replayed by a ``core.library.Module*`` node (``model_studio/library_nodes.py``).

``recording_constructors()`` is active while a model is built: every ``nn.Module`` keeps the arguments it was created
with. A module becomes a library node when its class is in an allowed library, those arguments encode as stored values
(``encode``) and the model called it only with graph tensors and plain values. Otherwise the reason is returned and the
node stays external, or (``merge_into_parent``) its parent module is tried instead.
"""

from __future__ import annotations

import contextlib
import functools
import json
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from backend.core.engines.model_studio.library_nodes import FORBIDDEN_CONFIG_KEYS, allowed

INIT_ATTRIBUTE = "_modelwright_init"
PLAIN = (bool, int, float, str, type(None))


class NotEncodable(ValueError):
    """A value a library node cannot store (a tensor, a module instance, an object of another library)."""


def _module_classes() -> list[type]:
    """Every loaded ``nn.Module`` subclass."""
    found: list[type] = []
    stack: list[type] = [nn.Module]
    while stack:
        cls = stack.pop()
        subclasses: list[type] = cls.__subclasses__()
        for sub in subclasses:
            if sub not in found:
                found.append(sub)
                stack.append(sub)
    return found


@contextlib.contextmanager
def recording_constructors() -> Iterator[None]:
    """While active, each new module of a loaded class keeps the arguments of its outermost constructor call
    (``INIT_ATTRIBUTE``): each class's own ``__init__`` is wrapped, and put back afterwards."""
    wrapped: list[tuple[type, Any]] = []

    def wrap(original: Any) -> Any:
        @functools.wraps(original)
        def init(self: nn.Module, *args: Any, **kwargs: Any) -> None:
            if INIT_ATTRIBUTE not in self.__dict__:
                object.__setattr__(self, INIT_ATTRIBUTE, (args, kwargs))
            original(self, *args, **kwargs)

        return init

    for cls in _module_classes():
        original = cls.__dict__.get("__init__")
        if original is not None and callable(original):
            wrapped.append((cls, original))
            type.__setattr__(cls, "__init__", wrap(original))
    try:
        yield
    finally:
        for cls, original in wrapped:
            type.__setattr__(cls, "__init__", original)


def class_path(obj: Any) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def encode(value: Any) -> Any:
    """A constructor or call argument as a stored value; raises NotEncodable."""
    if isinstance(value, PLAIN):
        if isinstance(value, float) and value != value:  # NaN does not survive JSON
            raise NotEncodable("a NaN number")
        return value
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, tuple):
        return {"$tuple": [encode(v) for v in value]}
    if isinstance(value, dict):
        if not all(isinstance(k, str) and not k.startswith("$") for k in value):
            raise NotEncodable("a dict whose keys are not plain names")
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, torch.dtype):
        return {"$dtype": str(value).removeprefix("torch.")}
    if isinstance(value, functools.partial):
        return {
            "$partial": _allowed_path(value.func),
            "args": [encode(v) for v in value.args],
            "kwargs": {k: encode(v) for k, v in value.keywords.items()},
        }
    if isinstance(value, type) and issubclass(value, nn.Module):
        return {"$class": _allowed_path(value)}
    if callable(value) and getattr(value, "__module__", "").startswith("torch.nn.functional"):
        return {"$class": _allowed_path(value)}
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict) and hasattr(type(value), "from_dict"):  # a library config (transformers)
        values = to_dict()
        if any(k in values for k in FORBIDDEN_CONFIG_KEYS):
            raise NotEncodable("a config that needs repository code")
        try:
            json.dumps(values)
        except (TypeError, ValueError) as exc:
            raise NotEncodable(f"a config with values that are not plain: {exc}") from exc
        return {"$config": _allowed_path(type(value)), "values": values}
    raise NotEncodable(f"a {type(value).__name__}")


def _allowed_path(obj: Any) -> str:
    path = f"{obj.__module__}.{obj.__qualname__}" if hasattr(obj, "__qualname__") else class_path(obj)
    if not allowed(path):
        raise NotEncodable(f"{path}, which is not in an allowed library")
    return path


def constructor(module: nn.Module) -> tuple[dict[str, Any] | None, str]:
    """The stored constructor of a module, or None and the reason it cannot be stored."""
    path = class_path(module)
    if not allowed(path):
        return None, f"{path} is not in an allowed library (torch, torchvision, timm, transformers)"
    recorded = module.__dict__.get(INIT_ATTRIBUTE)
    if recorded is None:
        return None, "its constructor arguments were not recorded"
    args, kwargs = recorded
    try:
        return {"args": [encode(v) for v in args], "kwargs": {k: encode(v) for k, v in kwargs.items()}}, ""
    except NotEncodable as exc:
        return None, f"its constructor takes {exc}"


def call_template(
    args: tuple[Any, ...], kwargs: dict[str, Any], graph: dict[int, int]
) -> tuple[dict[str, Any] | None, str]:
    """How a call is replayed: graph tensors (``graph``: tensor id -> input number) become ``{"$input": i}``, plain
    values stay; any other tensor (a mask or table computed outside the graph) makes the call not replayable."""

    def value(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            if id(v) not in graph:
                raise NotEncodable("a tensor computed outside the graph (such as a mask or a position table)")
            return {"$input": graph[id(v)]}
        if isinstance(v, tuple):
            return {"$tuple": [value(x) for x in v]}
        if isinstance(v, list):
            return [value(x) for x in v]
        if isinstance(v, PLAIN):
            return v
        raise NotEncodable(f"a {type(v).__name__}")

    try:
        return {"args": [value(v) for v in args], "kwargs": {k: value(v) for k, v in kwargs.items()}}, ""
    except NotEncodable as exc:
        return None, f"it is called with {exc}"
