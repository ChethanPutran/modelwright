"""The typed values that components exchange (D29 §4): what a value is, what it means, and how a batch of it is made.

A type describes information, not a model: ``ids`` (whole numbers that refer to a vocabulary or to class names),
``array`` (numbers with named axes), ``links`` (which item connects to which), ``mask`` (which positions count), and the
raw types that exist before preprocessing. ``mismatch`` and ``check_connections`` are the one check of whether what a
component gives can feed what another takes; ``batch`` joins examples without the caller knowing what they are.

The server will batch requests with this, so the module imports nothing from ``backend``; torch is loaded on first use.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

IDS, ARRAY, LINKS, MASK = "ids", "array", "links", "mask"
RAW_KINDS = ("text", "image", "audio", "video", "table")
VOCABULARY, CLASSES = "vocabulary", "classes"  # what ids refer to
GROUP = "group"  # the batch entry that says which example each joined item came from
LINK_ENDS = 2  # a links value is [2, E]: where each link starts and ends


class ValueTypeError(ValueError):
    """A type nobody registered, or examples that cannot be joined into a batch."""


@dataclass(frozen=True)
class ValueType:
    """One value of one example. A field left empty means "not said": a taker that leaves it empty accepts anything,
    a taker that states it needs the giver to state the same."""

    kind: str
    axes: tuple[str, ...] = ()  # names of the axes, e.g. ("channel", "height", "width")
    sizes: tuple[int | None, ...] = ()  # one per axis; None = differs between examples
    refers: str = ""  # ids: VOCABULARY or CLASSES
    vocabulary: str = ""  # ids of a vocabulary: which tokenizer (its fingerprint)
    classes: tuple[str, ...] = ()  # ids of classes: their names, in id order
    normalization: str = ""  # array: how it was scaled, e.g. "imagenet"
    between: str = ""  # links: the axis whose items they connect, e.g. "node"
    of: str = ""  # mask: the value it masks
    padding: float = 0  # what fills the short examples of a batch
    optional: bool = False  # a taker works without it

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueTypeError(f"Unknown value type {self.kind!r}; registered: {', '.join(KINDS)}")
        if self.sizes and len(self.sizes) != len(self.axes):
            raise ValueTypeError(f"{self.kind}: {len(self.sizes)} sizes for the {len(self.axes)} axes {self.axes}")
        if self.refers not in ("", VOCABULARY, CLASSES):
            raise ValueTypeError(f"ids refer to a {VOCABULARY} or to {CLASSES}, not {self.refers!r}")

    @classmethod
    def from_dict(cls, described: Mapping[str, Any]) -> ValueType:
        """A type written out with ``dataclasses.asdict``, as read back from JSON."""
        fields: dict[str, Any] = {name: tuple(v) if isinstance(v, list) else v for name, v in described.items()}
        return cls(**fields)


# --------------------------------------------------------------------------- the check


def _said(value: object) -> str:
    return ", ".join(map(str, value)) if isinstance(value, tuple) else str(value)


def mismatch(given: ValueType, taken: ValueType) -> str | None:
    """Why ``given`` cannot be used where ``taken`` is expected, or None when it can."""
    if given.kind != taken.kind:
        return f"{given.kind} given where {taken.kind} is expected"
    if taken.axes:
        if given.axes != taken.axes:
            return f"axes ({_said(given.axes) or 'not said'}) given where ({_said(taken.axes)}) are expected"
        for axis, have, want in zip(taken.axes, given.sizes, taken.sizes, strict=False):
            if want is not None and have != want:
                return f"the {axis} axis is {have or 'of varying size'} where {want} is expected"
    for name, label in (
        ("refers", "what the ids refer to"),
        ("vocabulary", "the vocabulary"),
        ("classes", "the class names"),
        ("normalization", "the normalization"),
        ("between", "what the links connect"),
        ("of", "what the mask covers"),
    ):
        have, want = getattr(given, name), getattr(taken, name)
        if want and have != want:
            return f"{label}: {_said(have) or 'not said'} given where {_said(want)} is expected"
    return None


def check_connections(gives: Mapping[str, ValueType], takes: Mapping[str, ValueType]) -> list[str]:
    """Every reason the values given cannot feed what is taken, each naming the value; empty when they can."""
    problems = []
    for name, taken in takes.items():
        if name not in gives:
            if not taken.optional:
                problems.append(f"{name}: nothing gives it ({taken.kind} is expected)")
        elif why := mismatch(gives[name], taken):
            problems.append(f"{name}: {why}")
    return problems


# --------------------------------------------------------------------------- batching

# (the examples' values, their type) -> (the batch, a mask of the positions that count or None when all do)
Batcher = Callable[[Sequence[Any], ValueType], tuple[Any, Any]]


def _as_list(values: Sequence[Any], kind: ValueType) -> tuple[Any, Any]:
    return list(values), None  # raw values are batched by the preprocessing that reads them


def _tensors(values: Sequence[Any]) -> list[torch.Tensor]:
    import torch

    return [torch.as_tensor(value) for value in values]


def _padded(values: Sequence[Any], kind: ValueType) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Stacked; examples of different sizes are padded at the end of each axis, with a mask of what is real."""
    import torch

    tensors = _tensors(values)
    if len({t.ndim for t in tensors}) != 1:
        raise ValueTypeError(f"{kind.kind} examples of different ranks cannot be batched")
    shapes = [t.shape for t in tensors]
    if len(set(shapes)) == 1:
        return torch.stack(tensors), None
    size = [max(shape[axis] for shape in shapes) for axis in range(tensors[0].ndim)]
    out = tensors[0].new_full(
        (len(tensors), *size), int(kind.padding) if not tensors[0].is_floating_point() else kind.padding
    )
    mask = torch.zeros((len(tensors), *size), dtype=torch.bool)
    for row, tensor in enumerate(tensors):
        where: tuple[int | slice, ...] = (row, *(slice(0, n) for n in tensor.shape))
        out[where] = tensor
        mask[where] = True
    return out, mask


KINDS: dict[str, Batcher] = {IDS: _padded, ARRAY: _padded, MASK: _padded, LINKS: _padded}
KINDS.update(dict.fromkeys(RAW_KINDS, _as_list))


def register_kind(name: str, batcher: Batcher) -> None:
    """Add a value type; ``batcher`` joins the values of several examples."""
    if name in KINDS:
        raise ValueTypeError(f"Value type {name!r} is already registered")
    KINDS[name] = batcher


def unregister_kind(name: str) -> None:
    KINDS.pop(name, None)


def _joined(examples: Sequence[Mapping[str, Any]], types: Mapping[str, ValueType], items: str) -> dict[str, Any]:
    """Examples that are sets of linked items: the values over ``items`` are laid end to end (never padded), the links
    renumbered to match, and ``group`` says which example each item came from."""
    import torch

    over = [name for name, kind in types.items() if kind.kind != LINKS and kind.axes[:1] == (items,)]
    if not over:
        raise ValueTypeError(f"Links connect the {items!r} items, but no value has them as its first axis")
    counts = [len(example[over[0]]) for example in examples]
    offsets = [sum(counts[:row]) for row in range(len(counts))]
    out: dict[str, Any] = {}
    for name in over:
        tensors = _tensors([example[name] for example in examples])
        if [len(t) for t in tensors] != counts:
            raise ValueTypeError(f"{name!r} and {over[0]!r} do not have the same number of {items} items")
        out[name] = torch.cat(tensors)
    for name, kind in types.items():
        if kind.kind == LINKS and kind.between == items:
            shifted = []
            for tensor, offset, count in zip(_tensors([e[name] for e in examples]), offsets, counts, strict=True):
                if tensor.ndim != LINK_ENDS or tensor.shape[0] != LINK_ENDS:
                    raise ValueTypeError(f"{name!r} must be [2, links]; it is {list(tensor.shape)}")
                if tensor.numel() and not 0 <= int(tensor.min()) <= int(tensor.max()) < count:
                    raise ValueTypeError(f"{name!r} links an item that is not there (there are {count})")
                shifted.append(tensor + offset)
            out[name] = torch.cat(shifted, dim=1)
    out[GROUP] = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    return out


def batch(examples: Sequence[Mapping[str, Any]], types: Mapping[str, ValueType]) -> dict[str, Any]:
    """One batch of the examples, value by value. A padded value brings a ``<name>_mask``."""
    if not examples:
        raise ValueTypeError("A batch needs at least one example")
    linked = {kind.between for kind in types.values() if kind.kind == LINKS}
    if len(linked) > 1:
        raise ValueTypeError(
            f"Links over more than one set of items cannot be batched yet: {_said(tuple(sorted(linked)))}"
        )
    out = _joined(examples, types, linked.pop()) if linked else {}
    for name, kind in types.items():
        if name in out:
            continue
        out[name], mask = KINDS[kind.kind]([example[name] for example in examples], kind)
        if mask is not None:
            out[f"{name}_mask"] = mask
    return out
