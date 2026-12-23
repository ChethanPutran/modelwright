"""Engine environments (D23 §10.3, E2): engines whose dependencies conflict with the base worker run in their own.

An **environment** is a name (``base`` for the normal worker). A step's environment comes from its engine: an engine
that needs its own registers an ``EnvironmentRule`` (the step type, the setting and the value that pick the engine),
and the controller stores the result with the step's compute settings (``compute_environment``). A compute unit runs
one environment (``ComputeUnit.environment``, one worker is one interpreter); the Placer sends a step only to units of
its environment. On the node, the environment is a Python (a venv, ``COMPUTE_ENVIRONMENT_PYTHONS``) for the
``process`` runtime and an image (``COMPUTE_ENVIRONMENT_IMAGES``) for the ``docker`` runtime; ``base`` is the agent's
own Python and ``COMPUTE_WORKER_IMAGE``.

Built-in rule: the DeepSpeed training strategy runs in ``deepspeed`` (phase 5c; the deepspeed extra and a CUDA
toolchain). Plugins add rules for their engines: ``modelwright-spark`` sends the ``pyspark`` preprocessing and
featurize engines to ``spark`` (D23 phase 6; the plugin and Java).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backend.core.pipeline.compute.nodes import BASE_ENVIRONMENT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EnvironmentRule:
    """Steps of ``node_type`` whose setting ``key`` is ``value`` run in ``environment``."""

    node_type: str
    key: str
    value: str
    environment: str


DEEPSPEED_ENVIRONMENT = "deepspeed"

ENVIRONMENT_RULES: list[EnvironmentRule] = [
    EnvironmentRule("training", "distributed_strategy", "deepspeed", DEEPSPEED_ENVIRONMENT),
]


def register_rule(rule: EnvironmentRule) -> Callable[[], None]:
    """Add a rule (a plugin's engine); returns the undo, which removes it only if this call added it."""
    if rule in ENVIRONMENT_RULES:
        return lambda: None
    ENVIRONMENT_RULES.append(rule)

    def undo() -> None:
        if rule in ENVIRONMENT_RULES:
            ENVIRONMENT_RULES.remove(rule)

    return undo


def environment_of(node_type: str, settings: dict[str, Any] | None) -> str:
    """The environment a step needs, from its engine (``base`` unless a rule matches)."""
    settings = settings or {}
    for rule in ENVIRONMENT_RULES:
        if rule.node_type == node_type and str(settings.get(rule.key, "")) == rule.value:
            return rule.environment
    return BASE_ENVIRONMENT


def _named(entries: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for entry in entries:
        name, _, value = entry.partition("=")
        found[name.strip()] = value.strip()
    return found


def python_for(environment: str, base_python: str) -> str | None:
    """The interpreter of ``environment`` on this node (process runtime); None when the node has none."""
    if environment == BASE_ENVIRONMENT:
        return base_python
    from backend.core.platform.config import settings

    return _named(settings.COMPUTE_ENVIRONMENT_PYTHONS).get(environment)


def image_for(environment: str) -> str | None:
    """The image of ``environment`` on this node (docker runtime); None when the node has none."""
    from backend.core.platform.config import settings

    if environment == BASE_ENVIRONMENT:
        return settings.COMPUTE_WORKER_IMAGE or None
    return _named(settings.COMPUTE_ENVIRONMENT_IMAGES).get(environment)
