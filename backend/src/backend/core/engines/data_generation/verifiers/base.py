"""What a verifier is: a check over generated records that keeps, drops (with a reason) or flags each one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext


class VerifierSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class VerifyResult:
    kept: list[GeneratedRecord]
    dropped: dict[str, int] = field(default_factory=dict)  # reason -> rows dropped
    metrics: dict[str, Any] = field(default_factory=dict)


Check = Callable[[list[GeneratedRecord], Any, GenerationContext], VerifyResult]


@dataclass(frozen=True)
class Verifier:
    id: str
    name: str
    description: str
    modalities: frozenset[str]  # where it applies
    settings: type[VerifierSettings]
    check: Check
    default_for: frozenset[str] = frozenset()  # modalities whose new generators get it in their chain
    # What the run loads before it starts, from the dataset its settings name (``dataset_id``): "texts" (one column,
    # GenerationContext.references) or "rows" (GenerationContext.reference_rows); None: nothing.
    reference: str | None = None
