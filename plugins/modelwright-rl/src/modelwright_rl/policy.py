"""Policies as Model Studio graphs.

A policy network is an MGIR model package (a small MLP: observation in, one output per action), turned into a torch
module by Model Studio's code generator, so it can be opened, read and changed in Model Studio like any other graph.
A trained policy is a folder (the artifact kind ``policy``):

- ``graph.json``: the model package; ``model.py``: the code generated from it; ``weights.safetensors``: its weights;
- ``spec.json``: ``kind`` "policy", the algorithm, the environment and its options, the observation size, the action
  space and, for continuous actions, the log standard deviation the policy samples with (PPO) or ``squash`` (SAC:
  the network gives a mean and a log spread per action; the action is the mean through tanh, scaled to the bounds).
"""

from __future__ import annotations

import json
import math
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.environments import ENVIRONMENTS
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import analyze

KIND = "policy"  # the artifact kind of a trained policy
GRAPH_FILE = "graph.json"


class PolicyError(ValueError):
    """A policy that cannot be built or read."""


@dataclass(frozen=True)
class Actions:
    kind: str  # "discrete" or "continuous"
    size: int  # choices (discrete) or values (continuous)
    low: float | None = None
    high: float | None = None


def flat(observation: Any) -> np.ndarray:
    return np.asarray(observation, dtype=np.float32).reshape(-1)


def describe(env: Any, env_id: str) -> tuple[int, Actions]:
    """The observation size and the action space of an environment (Gymnasium's are read from the environment)."""
    spec = ENVIRONMENTS.get(env_id)
    if hasattr(env, "action_info"):
        info = env.action_info()
        actions = Actions(info["kind"], info["size"], info.get("low"), info.get("high"))
    else:
        actions = Actions(spec.actions.kind, spec.actions.size, spec.actions.low, spec.actions.high)
    if spec.observation_shape:
        size = math.prod(spec.observation_shape)
    else:
        observation, _ = env.reset(seed=0)
        size = flat(observation).size
    if actions.size < 1:
        raise PolicyError(f"the {spec.label} environment has no actions a policy can choose")
    return size, actions


def mlp_package(name: str, inputs: int, outputs: int, hidden: int, layers: int) -> dict[str, Any]:
    """An MLP as a Model Studio package: ``observation`` [B, inputs] to ``out`` [B, outputs], Tanh between layers."""
    nodes: list[dict[str, Any]] = []
    width = inputs
    for i in range(1, layers + 1):
        nodes.append({"id": f"fc{i}", "uid": f"fc{i}", "op": "core.nn.Linear@1",
                      "params": {"in_features": width, "out_features": hidden}})  # fmt: skip
        nodes.append({"id": f"act{i}", "uid": f"act{i}", "op": "core.act.Tanh@1", "params": {}})
        width = hidden
    nodes.append({"id": "head", "uid": "head", "op": "core.nn.Linear@1",
                  "params": {"in_features": width, "out_features": outputs}})  # fmt: skip
    edges, previous = [], "$in:observation"
    for node in nodes:
        edges.append({"src": previous, "dst": f"{node['id']}:x"})
        previous = f"{node['id']}:out"
    edges.append({"src": previous, "dst": "$out:out"})
    layout = {"$in:observation": [0, 0], **{n["id"]: [0, 110 * (i + 1)] for i, n in enumerate(nodes)}}
    layout["$out:out"] = [0, 110 * (len(nodes) + 1)]
    return {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": name,
        "symbols": {"B": {"kind": "batch", "min": 1, "example": 8}},
        "definitions": {
            "Model": {
                "doc": f"A policy network: {inputs} observation values in, {outputs} outputs (one per action).",
                "inputs": [{"name": "observation", "type": {"dtype": "float32", "shape": ["B", inputs]}}],
                "outputs": [{"name": "out"}],
                "nodes": nodes,
                "edges": edges,
            }
        },
        "submodels": {"model": {"definition": "Model"}},
        "layout": {"Model": layout},
    }


def build(package: dict[str, Any]) -> tuple[Any, str]:
    """The torch module of a package, and the code generated for it."""
    analysis = analyze(ModelPackage.model_validate(package))
    if analysis.errors:
        raise PolicyError(f"the policy graph has errors: {analysis.errors[0].message}")
    source = generate(analysis)["files"][graph_runtime.MODEL_FILE]
    module = types.ModuleType("mgir_policy")
    exec(compile(source, f"<mgir:{graph_runtime.MODEL_FILE}>", "exec"), module.__dict__)  # platform-generated code
    return module.build_model(), source


def save(folder: Path, package: dict[str, Any], source: str, net: Any, spec: dict[str, Any],
         metrics: dict[str, Any]) -> None:  # fmt: skip
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    (folder / GRAPH_FILE).write_text(json.dumps(package, indent=2), encoding="utf-8")
    (folder / graph_runtime.MODEL_FILE).write_text(source, encoding="utf-8")
    weights = {k: v.detach().contiguous() for k, v in net.state_dict().items()}
    save_file(weights, str(folder / graph_runtime.WEIGHTS_FILE))
    (folder / graph_runtime.SPEC_FILE).write_text(json.dumps({"kind": KIND, **spec}, indent=2), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


class Policy:
    """A saved policy, ready to act."""

    def __init__(self, folder: Path) -> None:
        import torch
        from safetensors.torch import load_file

        spec = graph_runtime.read_json(folder / graph_runtime.SPEC_FILE)
        if spec.get("kind") != KIND:
            raise PolicyError(f"{folder} is not a policy (its spec.json has no kind 'policy')")
        self.spec = spec
        self.actions = Actions(**spec["actions"])
        package = json.loads((folder / GRAPH_FILE).read_text(encoding="utf-8"))
        self.net, _ = build(package)
        self.net.load_state_dict(load_file(str(folder / graph_runtime.WEIGHTS_FILE)))
        self.net.eval()
        self._torch = torch

    def act(self, observation: Any) -> Any:
        """The policy's best action: the highest-scoring choice, or the mean clipped to the action bounds."""
        with self._torch.no_grad():
            out = self.net(self._torch.from_numpy(flat(observation)).unsqueeze(0))[0].numpy()
        if self.actions.kind == "discrete":
            return int(out.argmax())
        if self.spec.get("squash"):  # SAC: the first half is the mean, squashed into the bounds
            return squash(out[: self.actions.size], self.actions).tolist()
        return clip_action(out, self.actions).tolist()


def squash(values: np.ndarray, actions: Actions) -> np.ndarray:
    """``tanh`` of ``values``, scaled from (-1, 1) to the action bounds."""
    low = -1.0 if actions.low is None else actions.low
    high = 1.0 if actions.high is None else actions.high
    return low + (np.tanh(values) + 1) * (high - low) / 2


def clip_action(values: np.ndarray, actions: Actions) -> np.ndarray:
    low = -1.0 if actions.low is None else actions.low
    high = 1.0 if actions.high is None else actions.high
    return np.clip(values, low, high)
