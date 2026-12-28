"""Helpers for the @stage:<stageId>:<outputKey> reference format."""
import re
from typing import NamedTuple

_ARTIFACT_RE = re.compile(r"^@stage:([^:]+):(.+)$")


class ArtifactRef(NamedTuple):
    stage_id: str
    output_key: str


def parse_artifact_ref(value: str | None) -> ArtifactRef | None:
    if not isinstance(value, str):
        return None
    m = _ARTIFACT_RE.match(value)
    if not m:
        return None
    return ArtifactRef(stage_id=m.group(1), output_key=m.group(2))


def retarget_artifact_ref(value: object, ids: dict[str, str]) -> object:
    """``value`` with the step of a reference renamed as ``ids`` says (a template's step keys to a pipeline's node
    ids); any other value as it is."""
    ref = parse_artifact_ref(value) if isinstance(value, str) else None
    if ref is None or ref.stage_id not in ids:
        return value
    return f"@stage:{ids[ref.stage_id]}:{ref.output_key}"


def is_artifact_ref(value: str | None) -> bool:
    return parse_artifact_ref(value) is not None