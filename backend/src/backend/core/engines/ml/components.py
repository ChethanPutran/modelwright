"""The components a run is assembled from (D29 §5): what each is, what it takes and gives, and the one check of whether
a choice of them fits together.

A component is a class, built with its options as keyword arguments, with ``takes`` and ``gives`` (names to
``ValueType``) and ``state_dict()`` / ``load_state_dict()`` for what it learnt, which is saved with the model as JSON.
Values are passed by name: what one gives is what a later one takes. By kind:

- ``source``: ``examples(path, validation_split, seed)`` returns ``(training, validation)``, each a sequence of
  examples (a mapping of value names to values); validation may be empty. One that has ``shards(path)``, the names of
  the data's pieces in a fixed order, and ``read(shard)``, its examples one at a time, is streamed instead: the data
  need not fit in memory, and the validation examples are picked by the seed (``training/stream.py``);
- ``preprocess``: ``fit(examples)`` learns its state by iterating over the training examples, ``__call__(example)`` returns the
  values it gives for one;
- ``model``: ``build()`` returns the ``torch.nn.Module``, whose ``forward`` takes the values it names as keyword
  arguments and returns a mapping of those it gives. A ``size(types)`` method is called before it in training, with
  the value types that reach the model, so it can take its shape from the data and keep that in its state;
- ``loss``: ``__call__(**values)`` returns one number to lower, the mean over the examples of the batch;
- ``metric``: ``__call__(**values)`` returns named numbers, each the mean over the examples of the batch;
- ``decode``: ``__call__(**values)`` returns the server's answer, a list with one JSON value for each record. Without
  one the server answers with class probabilities, or with the model's values as lists.

The server of a saved model runs its preprocessing, model and decode inside an image that has no platform code: the
module of each of these imports only installed libraries (named in ``requirements``) and
``backend.core.engines.ml.runtime.parts`` / ``.values``.

Declare ``takes`` and ``gives`` on the instance: they may depend on what was fitted, such as the class names. A
component that has nothing to learn subclasses ``Part`` and overrides nothing about state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Literal, cast

from backend.core.engines.ml.registry import Registry
from backend.core.engines.ml.runtime.parts import Part
from backend.core.engines.ml.runtime.values import ValueType, check_connections

ComponentKind = Literal["source", "preprocess", "model", "loss", "metric", "decode"]
KINDS: tuple[ComponentKind, ...] = ("source", "preprocess", "model", "loss", "metric", "decode")
__all__ = ["COMPONENTS", "KINDS", "ComponentError", "ComponentKind", "ComponentSpec", "Part", "build", "check", "of_kind"]


class ComponentError(ValueError):
    """A component that is not there, or a choice of components that does not fit together."""


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    kind: ComponentKind
    label: str
    entry: str  # "package.module:Class", imported when it is built
    summary: str = ""
    requirements: tuple[str, ...] = ()  # distributions a server needs besides torch, at this host's versions

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ComponentError(f"Unknown component kind {self.kind!r}; use one of {', '.join(KINDS)}")


COMPONENTS: Registry[ComponentSpec] = Registry("pipeline component")


for _name, _kind, _label, _class in (
    ("cross_entropy", "loss", "Cross-entropy (classes, tokens)", "CrossEntropy"),
    ("mean_squared_error", "loss", "Mean squared error (numbers)", "MeanSquaredError"),
    ("accuracy", "metric", "Accuracy", "Accuracy"),
):
    _entry = f"backend.core.engines.ml.losses:{_class}"
    COMPONENTS.register(_name, ComponentSpec(_name, cast("ComponentKind", _kind), _label, _entry))


def of_kind(kind: ComponentKind) -> list[ComponentSpec]:
    return [spec for name in COMPONENTS if (spec := COMPONENTS.get(name)).kind == kind]


def build(name: str, kind: ComponentKind, options: Mapping[str, Any] | None = None) -> Any:
    """The named component of ``kind``, with its options."""
    if name not in COMPONENTS or COMPONENTS.get(name).kind != kind:
        known = ", ".join(spec.name for spec in of_kind(kind)) or "none (a plugin adds them)"
        raise ComponentError(f"There is no {kind} component {name!r}; available: {known}")
    module, _, attr = COMPONENTS.get(name).entry.partition(":")
    factory = getattr(import_module(module), attr)
    try:
        return factory(**dict(options or {}))
    except TypeError as exc:  # an option it does not have
        raise ComponentError(f"{kind} {name!r}: {exc}") from exc


def check(
    source: Any, preprocess: Sequence[Any], model: Any, loss: Any, metrics: Sequence[Any] = (), decode: Any = None
) -> list[str]:
    """Every reason these cannot be connected, each naming the component and the value; empty when they can."""
    available: dict[str, ValueType] = dict(source.gives)
    problems: list[str] = []
    chain: list[tuple[str, Any]] = [(f"preprocess {i}", part) for i, part in enumerate(preprocess, start=1)]
    chain += [("model", model), ("loss", loss)] + [(f"metric {i}", part) for i, part in enumerate(metrics, start=1)]
    if decode is not None:
        chain.append(("decode", decode))
    for role, part in chain:
        problems += [f"{role} ({type(part).__name__}), {why}" for why in check_connections(available, part.takes)]
        available.update(getattr(part, "gives", {}))
    return problems
