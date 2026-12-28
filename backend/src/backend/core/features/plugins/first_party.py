"""The plugins that ship in the repository's ``plugins/`` folder, for the Plugins screen's "Available" list.

The platform never downloads plugin code (it runs in the API process), so this only tells the operator what exists and
how to install it: a ``plugin-<name>`` extra of the backend, or the ``PLUGINS`` build argument of the Docker image.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FirstPartyPlugin:
    name: str
    label: str
    kind: str
    description: str

    @property
    def extra(self) -> str:
        return f"plugin-{self.name}"

    @property
    def install(self) -> str:
        return f"cd backend && uv sync --extra cpu --extra cloud-storage --extra hubs --extra {self.extra}"

    @property
    def docker(self) -> str:
        return f'docker build --build-arg PLUGINS="{self.name}" --build-context plugins=plugins -t <image> backend'


FIRST_PARTY: tuple[FirstPartyPlugin, ...] = (
    FirstPartyPlugin(
        "polars", "Polars", "data_framework", "Run data-pipeline table steps on Polars instead of pandas."
    ),
    FirstPartyPlugin(
        "spark",
        "Apache Spark",
        "processing_engine",
        "Spark for data pipelines, text preprocessing and image-caption cleaning (brings a Java runtime in Docker).",
    ),
    FirstPartyPlugin(
        "web-text",
        "Web text",
        "data_step",
        "Data-pipeline steps for web text: WARC source, extract text, detect language, tokenize.",
    ),
    FirstPartyPlugin(
        "rl",
        "Reinforcement learning",
        "stage",
        "Environments, recorded episodes, policies (DQN, PPO, SAC, behaviour cloning, CQL) and their evaluation.",
    ),
    FirstPartyPlugin(
        "robotics",
        "Robot learning",
        "stage",
        "A simulated arm, demonstrations (recorded or from LeRobot), imitation learning and a small VLA.",
    ),
    FirstPartyPlugin(
        "sciml",
        "Scientific machine learning",
        "stage",
        "Physics simulations, physics-informed networks, neural operators and learned laws of motion.",
    ),
)


def is_installed(plugin: FirstPartyPlugin, installed_ids: set[str]) -> bool:
    """Whether a registered plugin is this one (its id or source is ``modelwright-<name>`` or ends with the name)."""
    wanted = {plugin.name, f"modelwright-{plugin.name}", f"modelwright_{plugin.name.replace('-', '_')}"}
    return any(i in wanted or i.endswith(plugin.name) for i in installed_ids)
