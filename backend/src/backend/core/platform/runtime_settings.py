"""Settings an admin may change from the Settings screen while the platform runs (TODO.md "Editable runtime settings").

Only the settings in ``RuntimeSettingsUpdate`` are editable: a small, explicit allow-list, each with its limits. A saved
value is kept in ``<USER_CONFIG_PATH>/runtime_settings.json`` (``var/config`` by default), overrides ``backend/.env``, and is
applied to the process's ``Settings`` at start-up (``config.py``) and at once when saved. Nothing here writes ``.env`` or
the process environment (ISS-0022). The model is the single source of the limits the catalog shows and the API enforces.

This module imports no other backend module, so ``config.py`` can apply the saved values when it creates ``settings``.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from annotated_types import Ge, Le
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

logger = logging.getLogger(__name__)

OVERRIDES_FILE_NAME = "runtime_settings.json"


class SettingsHolder(Protocol):
    """What this module needs of ``Settings``: where the saved values live (the editable values are set by name)."""

    USER_CONFIG_PATH: Path


class RuntimeSettingsUpdate(BaseModel):
    """The editable settings and their limits. A field left out (or null) keeps its current value."""

    model_config = ConfigDict(extra="forbid")

    PIPELINE_WORKERS: int | None = Field(
        None, ge=1, le=64, description="Workers in the local job pool; resized at once"
    )
    MAX_UPLOAD_MB: int | None = Field(
        None, ge=1, le=102_400, description="Largest dataset upload in MB; checked from the next upload"
    )
    SCRAPER_MAX_REQUESTS_PER_SECOND: float | None = Field(
        None, ge=0.1, le=20, description="Ceiling on each scraper's request rate; applies from the next run"
    )
    ORCHESTRATION_BACKEND: Literal["local", "shared_memory", "ray"] | None = Field(
        None, description="Where pipeline steps run; applies after the API restarts (D23 §12.2)"
    )
    COMPUTE_IDLE_GPU_TAKES_CPU: bool | None = Field(
        None, description="An idle GPU unit may take CPU steps while no GPU step waits (D23 §8.2); applies at once"
    )
    COMPUTE_FAIR_SHARE_HOURS: float | None = Field(
        None, ge=0, le=24 * 31, description="Window of recent use that orders waiting steps by project (D23 §8.6)"
    )
    COMPUTE_QUOTA_MAX_CONCURRENT_STEPS: int | None = Field(
        None, ge=0, le=10_000, description="Default steps a project runs at once; 0 = no limit (D23 §12.2)"
    )
    COMPUTE_QUOTA_GPU_HOURS_MONTH: float | None = Field(
        None, ge=0, description="Default GPU-hours per project and month; 0 = no limit"
    )
    COMPUTE_QUOTA_MEMORY_GB: float | None = Field(
        None, ge=0, description="Default memory a project reserves at once (GB); 0 = no limit"
    )

    @model_validator(mode="after")
    def _names_a_setting(self) -> RuntimeSettingsUpdate:
        if not self.values():
            raise ValueError("Give at least one setting to change")
        return self

    def values(self) -> dict[str, Any]:
        """The settings this update changes."""
        return self.model_dump(exclude_none=True)


EDITABLE_KEYS: tuple[str, ...] = tuple(RuntimeSettingsUpdate.model_fields)

# Settings whose new value reaches the code only when the process starts again: saved now, applied to ``Settings`` at
# the next start (``apply_saved``), so the running process keeps one consistent value. The pool is resized, and the
# other settings are read when they are used.
RESTART_REQUIRED_KEYS: frozenset[str] = frozenset({"ORCHESTRATION_BACKEND"})


def limits(key: str) -> tuple[float | None, float | None]:
    """The (minimum, maximum) an editable setting may take, from the model's constraints."""
    lowest: float | None = None
    highest: float | None = None
    for constraint in RuntimeSettingsUpdate.model_fields[key].metadata:
        if isinstance(constraint, Ge):
            lowest = float(cast(float, constraint.ge))
        elif isinstance(constraint, Le):
            highest = float(cast(float, constraint.le))
    return lowest, highest


def overrides_path(user_config_path: Path) -> Path:
    return user_config_path / OVERRIDES_FILE_NAME


def load_overrides(path: Path) -> dict[str, Any]:
    """The saved values; an unreadable or invalid file is logged and ignored, so the platform still starts."""
    if not path.exists():
        return {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return RuntimeSettingsUpdate.model_validate(saved).values() if saved else {}
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.error("Ignoring the saved runtime settings in %s: %s", path, exc)
        return {}


def apply_saved(cfg: SettingsHolder) -> dict[str, Any]:
    """Start-up: apply the saved values to ``cfg`` (they override ``backend/.env``); returns them."""
    saved = load_overrides(overrides_path(cfg.USER_CONFIG_PATH))
    for key, value in saved.items():
        setattr(cfg, key, value)
    return saved


def save(cfg: SettingsHolder, update: RuntimeSettingsUpdate) -> dict[str, tuple[Any, Any]]:
    """Persist the update next to the earlier saved values, apply it to ``cfg`` and return the changes (before, after).

    The file is replaced atomically, so a crash never leaves half a file."""
    path = overrides_path(cfg.USER_CONFIG_PATH)
    merged = {**load_overrides(path), **update.values()}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)
    changes: dict[str, tuple[Any, Any]] = {}
    for key, value in update.values().items():
        before = getattr(cfg, key)
        if before != value:
            changes[key] = (before, value)
        if key not in RESTART_REQUIRED_KEYS:
            setattr(cfg, key, value)
    logger.info("Runtime settings saved: %s", ", ".join(f"{k}={v}" for k, v in update.values().items()))
    return changes


def current_overrides(cfg: SettingsHolder) -> dict[str, Any]:
    """The values saved from the Settings screen (what a backup of the settings must carry)."""
    return load_overrides(overrides_path(cfg.USER_CONFIG_PATH))


def replace_overrides(
    cfg: SettingsHolder, values: dict[str, Any], base: Mapping[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """Make ``values`` the saved overrides (restore of a backup; empty = reset): keys no longer overridden go back to
    their ``base`` value (``backend/.env`` or the default). Returns the changes as (before, after).

    Raises ``pydantic.ValidationError`` when a value is outside its limits (nothing is written)."""
    wanted = {k: v for k, v in values.items() if k in EDITABLE_KEYS}
    checked = RuntimeSettingsUpdate.model_validate(wanted).values() if wanted else {}
    path = overrides_path(cfg.USER_CONFIG_PATH)
    previous = load_overrides(path)
    if checked:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(checked, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(partial, path)
    else:
        path.unlink(missing_ok=True)
    changes: dict[str, tuple[Any, Any]] = {}
    for key in {*previous, *checked}:
        after = checked.get(key, base[key])
        before = getattr(cfg, key)
        if before != after:
            changes[key] = (before, after)
        if key not in RESTART_REQUIRED_KEYS:
            setattr(cfg, key, after)
    logger.info("Runtime settings replaced: %s", ", ".join(f"{k}={v}" for k, v in checked.items()) or "none (reset)")
    return changes


def is_overridden(cfg: SettingsHolder, key: str) -> bool:
    """Whether the value of ``key`` was saved from the Settings screen (rather than set in ``backend/.env``)."""
    return key in load_overrides(overrides_path(cfg.USER_CONFIG_PATH))


def pending_value(cfg: SettingsHolder, key: str) -> Any | None:
    """For a setting that applies after a restart: the saved value when it differs from the one in effect."""
    if key not in RESTART_REQUIRED_KEYS:
        return None
    saved = load_overrides(overrides_path(cfg.USER_CONFIG_PATH)).get(key)
    current = getattr(cfg, key)
    current = getattr(current, "value", current)
    return saved if saved is not None and saved != current else None
