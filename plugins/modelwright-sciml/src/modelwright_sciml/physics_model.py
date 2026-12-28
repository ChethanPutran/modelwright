"""A model of a physical system as an artifact (kind ``physics_model``): what every learning stage of the plugin
saves and "Evaluate physics model" reads. The folder holds ``physics.json`` (how it was learned, the system, its
sizes) and ``weights.safetensors``; a physics-informed network's also has its Model Studio graph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

KIND = "physics_model"
CONFIG_FILE, WEIGHTS_FILE = "physics.json", "weights.safetensors"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_physics_model(path: str | Path) -> bool:
    return (Path(path) / CONFIG_FILE).is_file()


def save(folder: Path, config: dict[str, Any], weights: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    (folder / CONFIG_FILE).write_text(json.dumps({"kind": KIND, **config}, indent=2), encoding="utf-8")
    if weights:
        save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()}, str(folder / WEIGHTS_FILE))


def read_config(folder: Path) -> dict[str, Any]:
    if not is_physics_model(folder):
        raise ValueError(f"{folder} holds no physics model: connect a step that learns one")
    config: dict[str, Any] = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
    return config


def load_weights(folder: Path, net: nn.Module) -> None:
    from safetensors.torch import load_file

    net.load_state_dict(load_file(str(folder / WEIGHTS_FILE)))
    net.eval()


def mlp(inputs: int, outputs: int, width: int, layers: int) -> nn.Sequential:
    """Smooth layers (tanh), since the plugin differentiates its networks."""
    parts: list[nn.Module] = []
    for i in range(layers):
        parts += [nn.Linear(inputs if i == 0 else width, width), nn.Tanh()]
    return nn.Sequential(*parts, nn.Linear(width, outputs))
