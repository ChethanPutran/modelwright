"""What a generator yields and what it may use while it runs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class GeneratorError(ValueError):
    """A generator or verifier cannot run with its settings; ``field`` names the setting when known."""

    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


@dataclass
class GeneratedRecord:
    """One generated example: its values and, for image kinds, the file written for it."""

    fields: dict[str, Any] = field(default_factory=dict)
    image: Path | None = None


@dataclass
class GenerationContext:
    """The seed, the pause/stop/time check (call it in loops) and a folder for files (image kinds need one)."""

    seed: int
    checkpoint: Callable[[], None] = lambda: None
    work_dir: Path | None = None

    def folder(self) -> Path:
        if self.work_dir is None:
            raise GeneratorError("This generator writes files and needs a work folder")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        return self.work_dir
