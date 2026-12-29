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
from urllib.parse import urlsplit

from annotated_types import Ge, Le
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from backend.core.platform.backends import BUILT_IN_EXECUTION, EXECUTION_BACKENDS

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
    ORCHESTRATION_BACKEND: str | None = Field(
        None, pattern=r"^[a-z][a-z0-9_-]{0,63}$", description="Where pipeline steps run; applies after the API restarts (D23 §12.2)"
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

    DATA_GENERATION_LLM_URLS: list[str] | None = Field(
        None, max_length=100, description="Private-network base URLs LLM data generators may call; applies at once"
    )
    SCRAPER_ALLOW_PRIVATE_NETWORKS: bool | None = Field(None, description="Scrapers may reach private networks")
    INPUT_PATH_ROOTS: list[str] | None = Field(
        None, max_length=100, description="Extra absolute folders stage inputs may read"
    )
    INPUT_PATH_CHECK: bool | None = Field(None, description="Check literal stage-input paths against the allowed roots")
    CORS_ORIGINS: list[str] | None = Field(
        None, max_length=100, description="Browser origins the API accepts; applies after the API restarts"
    )
    ASSISTANT_PROVIDER: Literal["anthropic", "openai"] | None = Field(None, description="Assistant provider")
    ASSISTANT_BASE_URL: str | None = Field(None, max_length=500, description="Assistant API base URL ('' = default)")
    ASSISTANT_MODEL: str | None = Field(None, min_length=1, max_length=200, description="Assistant model name")
    ASSISTANT_TIMEOUT_SECONDS: int | None = Field(None, ge=10, le=900, description="Assistant request timeout")
    COMPUTE_GPU_HOUR_RATE: float | None = Field(None, ge=0, description="Price of a GPU-hour; 0 = no rate")
    COMPUTE_CURRENCY: str | None = Field(None, pattern=r"^[A-Z]{3}$", description="ISO 4217 currency code")
    COMPUTE_MONTHLY_BUDGET: float | None = Field(None, ge=0, description="Monthly compute budget; 0 = none")
    COMPUTE_MACHINE_RATES: list[str] | None = Field(None, max_length=1000, description="'machine_id=rate' entries")
    COMPUTE_REQUIRE_REGISTRATION: bool | None = Field(None, description="Shared workers must register")
    COMPUTE_ENFORCE_BUDGET: bool | None = Field(None, description="Refuse steps beyond the monthly budget")
    COMPUTE_PREEMPTION: bool | None = Field(None, description="Allow preempting running steps")
    COMPUTE_PREEMPTION_GRACE_SECONDS: int | None = Field(None, ge=0, le=3600, description="Preemption grace period")
    COMPUTE_MACHINE_HISTORY_DAYS: int | None = Field(None, ge=0, le=36_500, description="Machine history; 0 = keep")
    COMPUTE_CRASH_RESUME_MAX_ATTEMPTS: int | None = Field(None, ge=0, le=1000, description="Resume attempts after a crash")
    SHARED_MEMORY_LEASE_SECONDS: int | None = Field(None, ge=1, le=86_400, description="Worker lease length")
    SHARED_MEMORY_NODE_TIMEOUT_SECONDS: int | None = Field(None, ge=0, le=604_800, description="Step timeout; 0 = none")
    SPARK_CONF: list[str] | None = Field(None, max_length=200, description="'spark.key=value' entries")
    AUDIT_RETENTION_DAYS: int | None = Field(None, ge=1, le=36_500, description="Days audit events are kept")
    SECRET_ROTATION_DAYS: int | None = Field(None, ge=0, le=36_500, description="Secret rotation reminder; 0 = off")

    @field_validator("DATA_GENERATION_LLM_URLS", "CORS_ORIGINS")
    @classmethod
    def _http_urls(cls, urls: list[str] | None) -> list[str] | None:
        if urls is None:
            return None
        cleaned = [u.strip() for u in urls if u.strip()]
        for url in cleaned:
            parts = urlsplit(url)
            if url != "*" and (parts.scheme not in ("http", "https") or not parts.hostname):
                raise ValueError(f"{url!r} is not an http(s) URL")
        return cleaned

    @field_validator("ASSISTANT_BASE_URL")
    @classmethod
    def _assistant_url(cls, url: str | None) -> str | None:
        if url is None or not url.strip():
            return None if url is None else ""
        parts = urlsplit(url.strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"{url!r} is not an http(s) URL")
        return url.strip()

    @field_validator("INPUT_PATH_ROOTS")
    @classmethod
    def _absolute_paths(cls, paths: list[str] | None) -> list[str] | None:
        if paths is None:
            return None
        cleaned = [p.strip() for p in paths if p.strip()]
        for path in cleaned:
            if not Path(path).is_absolute():
                raise ValueError(f"{path!r} is not an absolute path")
        return cleaned

    @field_validator("COMPUTE_MACHINE_RATES")
    @classmethod
    def _machine_rates(cls, entries: list[str] | None) -> list[str] | None:
        if entries is None:
            return None
        cleaned = [e.strip() for e in entries if e.strip()]
        for entry in cleaned:
            name, sep, rate = entry.partition("=")
            try:
                valid = bool(sep and name.strip()) and float(rate) >= 0
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"entries are 'machine_id=rate' with rate >= 0, got {entry!r}")
        return cleaned

    @field_validator("SPARK_CONF")
    @classmethod
    def _spark_conf(cls, entries: list[str] | None) -> list[str] | None:
        if entries is None:
            return None
        cleaned = [e.strip() for e in entries if e.strip()]
        for entry in cleaned:
            key, sep, value = entry.partition("=")
            if not sep or not key.strip().startswith("spark.") or not value.strip():
                raise ValueError(f"entries are 'spark.key=value', got {entry!r}")
        return cleaned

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
RESTART_REQUIRED_KEYS: frozenset[str] = frozenset({"ORCHESTRATION_BACKEND", "CORS_ORIGINS", "SHARED_MEMORY_LEASE_SECONDS"})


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


class UnknownExecutionBackendError(ValueError):
    """An execution backend this server does not have: it would not start again with it."""


def _check_backend(backend: str | None) -> None:
    """Checked when a value is saved, not in the model: the saved file is read before the plugins load."""
    if backend is not None and backend not in (*BUILT_IN_EXECUTION, *EXECUTION_BACKENDS):
        known = ", ".join((*BUILT_IN_EXECUTION, *EXECUTION_BACKENDS))
        raise UnknownExecutionBackendError(f"ORCHESTRATION_BACKEND: no execution backend {backend!r} here ({known})")


def save(cfg: SettingsHolder, update: RuntimeSettingsUpdate) -> dict[str, tuple[Any, Any]]:
    """Persist the update next to the earlier saved values, apply it to ``cfg`` and return the changes (before, after).

    The file is replaced atomically, so a crash never leaves half a file."""
    _check_backend(update.ORCHESTRATION_BACKEND)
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
    _check_backend(checked.get("ORCHESTRATION_BACKEND"))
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
