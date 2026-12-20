"""Hashes that say what a run and each of its steps were made of (D22 §5).

- ``config_hash``: the step's resolved settings, canonical JSON, credential-like values left out (so a token cannot be
  guessed from a hash, and rotating one does not change the hash).
- ``definition_hash``: the pipeline document the run started with (steps, settings, edges).
- ``step_fingerprint``: the step type, its ``config_hash``, the content hashes of its inputs and the code version. Two
  steps with equal fingerprints would produce the same thing; ``None`` when an input's content hash is not known.

Pure functions over plain data, so they are stored in the run snapshot and compared without the run being alive.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from backend.core.pipeline.engine.job_view import SECRET_KEYS


def _without_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_secrets(v) for k, v in value.items() if not any(s in str(k).lower() for s in SECRET_KEYS)}
    if isinstance(value, (list, tuple)):
        return [_without_secrets(v) for v in value]
    return value


def digest(value: Any) -> str:
    """sha256 of the canonical JSON of ``value`` (sorted keys, no whitespace; unknown types as their ``str``)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_hash(settings: dict[str, Any] | None) -> str:
    return digest(_without_secrets(settings or {}))


def definition_hash(definition: dict[str, Any] | None) -> str | None:
    return digest(_without_secrets(definition)) if definition else None


def step_fingerprint(
    step_type: str,
    settings_hash: str,
    input_hashes: dict[str, Any] | None,
    has_inputs: bool,
    code_version: str | None,
) -> str | None:
    """The step's fingerprint, or None when it has inputs whose content hashes are not recorded (yet).

    ``has_inputs``: the step depends on an upstream step or reads a wired artifact. A step with none (a source) is
    fully described by its type, settings and code version.
    """
    pairs: list[tuple[str, str]] = []
    for field, entry in sorted((input_hashes or {}).items()):
        sha = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(sha, str) or not sha:
            return None
        pairs.append((field, sha))
    if has_inputs and not pairs:
        return None
    return digest({"type": step_type, "config": settings_hash, "inputs": pairs, "code": code_version})
