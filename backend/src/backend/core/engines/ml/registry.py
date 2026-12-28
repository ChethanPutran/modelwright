"""A small named registry shared by the modality, task and backend axes (docs/architecture/modality-generalization.md).

An entry is either the object itself or a ``"package.module:attr"`` string that is imported on first use, so listing a
modality does not import torch or transformers.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator


class UnknownEntryError(KeyError):
    """Raised for a name nobody registered; the message lists what is registered."""

    def __str__(self) -> str:
        return str(self.args[0])


class Registry[T]:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, T | str] = {}

    def register(self, name: str, entry: T | str) -> None:
        if name in self._entries:
            raise ValueError(f"{self.kind} {name!r} is already registered")
        self._entries[name] = entry

    def unregister(self, name: str) -> None:
        """Remove an entry, as a plugin that registered it is switched off; an unknown name is ignored."""
        self._entries.pop(name, None)

    def get(self, name: str) -> T:
        try:
            entry = self._entries[name]
        except KeyError:
            raise UnknownEntryError(
                f"Unknown {self.kind} {name!r}; registered: {', '.join(self.names()) or 'none'}"
            ) from None
        if isinstance(entry, str):
            module, _, attr = entry.partition(":")
            entry = getattr(importlib.import_module(module), attr)
            self._entries[name] = entry
        return entry

    def names(self) -> list[str]:
        return list(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)
