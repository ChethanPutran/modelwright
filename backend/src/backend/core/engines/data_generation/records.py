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
    """One generated example: its values and, for image and audio kinds, the file written for it."""

    fields: dict[str, Any] = field(default_factory=dict)
    image: Path | None = None
    audio: Path | None = None


def _no_secret(name: str) -> str:
    raise GeneratorError(f"secret://{name} is not available to this run", "settings")


@dataclass
class GenerationContext:
    """The seed, the pause/stop/time check (call it in loops), a folder for files (image kinds need one) and, for
    kinds that call a model, the run's secrets, response cache, cost cap, progress and an injectable client."""

    seed: int
    checkpoint: Callable[[], None] = lambda: None
    work_dir: Path | None = None
    preview: bool = False  # a preview: kinds that fit a model use less data and fewer epochs
    secret: Callable[[str], str] = _no_secret  # secret name -> value (read through the project's secret store)
    cache_dir: Path | None = None  # where model responses are cached; None: no cache
    max_cost: float | None = None  # the run's cost cap in the kind's currency; None: the kind's own cap only
    progress: Callable[[float, str], None] = lambda fraction, message: None
    llm_client: Callable[[Any], Any] | None = None  # settings -> client; tests pass a fake, None builds the real one
    model_loader: Callable[[Any], Any] | None = None  # settings -> local model (diffusion, speech); tests pass one, None loads it
    # What the kind measured (requests, tokens, cost, cache hits, why it stopped) and rows it rejected by reason; the
    # run copies them into the result's metrics and funnel.
    metrics: dict[str, Any] = field(default_factory=dict)
    rejected: dict[str, int] = field(default_factory=dict)
    # Texts of datasets a verifier compares against, by (dataset id, column), loaded before the run (decontamination).
    references: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    # Rows of datasets a verifier compares against, by dataset id, loaded before the run (fidelity).
    reference_rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def folder(self) -> Path:
        if self.work_dir is None:
            raise GeneratorError("This generator writes files and needs a work folder")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        return self.work_dir
