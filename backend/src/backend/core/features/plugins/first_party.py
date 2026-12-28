"""The plugins that ship in the repository's ``plugins/`` folder, for the Plugins screen's "Available" list.

These are the only plugins the screen can install (``installer.py``), since plugin code runs in the API process. An
operator can also add one with a ``plugin-<name>`` extra of the backend, or the ``PLUGINS`` build argument of the Docker
image.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FirstPartyPlugin:
    name: str
    label: str
    kind: str
    description: str
    needs: str = ""  # what the machine must have besides Python packages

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
        "Spark for data pipelines, text preprocessing and image-caption cleaning.",
        needs="Java 17 or later on the server. In Docker, build the image with PLUGINS=\"spark\" instead, which adds it.",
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
    """Whether a registered plugin is this one (its id or source is the name or ``modelwright-<name>``)."""
    wanted = {plugin.name, f"modelwright-{plugin.name}", f"modelwright_{plugin.name.replace('-', '_')}"}
    return bool(wanted & installed_ids)
