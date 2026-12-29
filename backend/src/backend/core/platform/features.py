"""Features that plugins provide (D27 §5, kind ``feature``): the work behind a screen whose routes, tables and contracts
are in the core, such as labeling.

The routes ask for the feature's service, and the handlers of its jobs for their work. While no plugin provides the
feature, both say which plugin to install. The registry is in the platform layer, so every layer can ask it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from backend.core.platform.backends import load_plugins
from backend.core.platform.first_party import install_hint, provider


@dataclass(frozen=True)
class Feature:
    """``service(...)`` makes the object the feature's routes call; ``jobs`` maps a job's name to its coroutine function.
    The arguments of both are the feature's own contract in the core (e.g. ``features/labeling/contract.py``)."""

    id: str
    label: str
    service: Callable[..., Any]
    jobs: Mapping[str, Callable[..., Awaitable[dict[str, Any]]]] = field(default_factory=dict)


FEATURES: dict[str, Feature] = {}


class FeatureUnavailableError(LookupError):
    """No enabled plugin provides the feature; the message says what to do."""


def add_feature(feature: Feature) -> Callable[[], None]:
    """Register a plugin's feature; returns the undo."""
    if feature.id in FEATURES:
        raise ValueError(f"feature {feature.id!r} is already registered")
    FEATURES[feature.id] = feature

    def undo() -> None:
        FEATURES.pop(feature.id, None)

    return undo


def get_feature(feature_id: str) -> Feature:
    """The feature, after loading the enabled plugins when this process has not (a worker)."""
    if feature_id not in FEATURES:
        load_plugins()
    found = FEATURES.get(feature_id)
    if found is None:
        plugin = provider("feature", feature_id)
        if plugin is None:
            raise FeatureUnavailableError(f"No plugin provides the feature {feature_id!r}")
        label = plugin.provides["feature"][feature_id]
        raise FeatureUnavailableError(f"{label} is not available: {install_hint(plugin)}")
    return found
