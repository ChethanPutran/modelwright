"""The "Learn the laws of motion" stage: a neural ODE, a Hamiltonian network or SINDy, from recorded movement."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_sciml import dynamics, physics_model, solutions
from modelwright_sciml.simulate import COLOR, wait_or_stop

REPORTS = 50
SUBSTEPS = 2


class LearnDynamicsSettings(BaseModel):
    solutions_path: str = ""  # filled from the step before it
    method: Literal["hamiltonian", "neural_ode", "sindy"] = "hamiltonian"
    steps: int = Field(1500, ge=10, le=200_000)
    batch_size: int = Field(256, ge=8, le=8192)
    learning_rate: float = Field(3e-3, gt=0, le=0.1)
    hidden: int = Field(64, ge=4, le=512)
    layers: int = Field(2, ge=1, le=6)
    unroll: int = Field(4, ge=1, le=32, description="moments predicted in a row while learning")
    degree: int = Field(2, ge=1, le=4, description="SINDy: highest product of the state's parts")
    threshold: float = Field(0.1, ge=0, le=10, description="SINDy: smaller coefficients are dropped")
    seed: int = Field(0, ge=0, le=2**31 - 1)


def learn(config: LearnDynamicsSettings, context: StageContext) -> dict[str, Any]:
    if not config.solutions_path:
        raise ValueError("no movement to learn from: connect a Simulate physics step with a pendulum")
    meta, _, observed = solutions.read(Path(config.solutions_path))
    system = meta.spec
    if system.kind != "pendulum":
        raise ValueError(f"{system.label} is a field; learn it with Learn a simulator")
    if config.method == "hamiltonian" and meta.coefficients.get("damping"):
        raise ValueError(
            "a damped pendulum loses energy, which a Hamiltonian network cannot; use a neural ODE or SINDy"
        )
    names, span = list(system.state), meta.times[1] - meta.times[0]
    model_config: dict[str, Any] = {"method": config.method, "system": system.id, "coefficients": meta.coefficients,
                                    "span": span, "moments": len(meta.times), "state": names}  # fmt: skip
    out = context.output_dir / physics_model.KIND
    if config.method == "sindy":
        return _find_equations(config, observed.astype(np.float64), model_config, out, system.laws)
    if observed.shape[1] <= config.unroll:
        raise ValueError(f"keep more than {config.unroll} moments in Simulate physics, or predict fewer in a row")
    model_config |= {"width": config.hidden, "layers": config.layers}
    torch.manual_seed(config.seed)
    device = physics_model.device()
    net = dynamics.build(model_config).to(device).train()
    data = torch.from_numpy(observed).to(device)
    spread = data.std(dim=(0, 1)).clamp_min(1e-6)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.steps)
    generator = torch.Generator().manual_seed(config.seed)
    losses: list[list[float]] = []
    every = max(1, config.steps // REPORTS)
    for i in range(1, config.steps + 1):
        wait_or_stop(context.hooks, "learning the laws of motion")
        case = torch.randint(len(data), (config.batch_size,), generator=generator).to(device)
        moment = torch.randint(data.shape[1] - config.unroll, (config.batch_size,), generator=generator).to(device)
        state, loss = data[case, moment], torch.zeros((), device=device)
        for k in range(1, config.unroll + 1):
            state = dynamics.step(net, state, span, SUBSTEPS)
            loss = loss + (((state - data[case, moment + k]) / spread) ** 2).mean() / config.unroll
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if i % every == 0 or i == config.steps:
            losses.append([i, loss.item()])
            context.hooks.report(
                100 * i / config.steps, f"Step {i} of {config.steps}: loss {losses[-1][1]:.2e}", {"loss": losses[-1][1]}
            )
    physics_model.save(out, model_config, net.state_dict())
    return {
        "artifacts": {physics_model.KIND: str(out)},
        "summary": f"{dynamics.METHODS[config.method]} of {system.label.lower()} from {len(data)} recordings, loss {losses[-1][1]:.2e}",
        "metrics": {"loss": round(losses[-1][1], 9), "recordings": len(data), "parameters": sum(p.numel() for p in net.parameters())},
        "views": [{"viewer": "chart", "title": "Loss while learning", "x_label": "Step", "y_label": "log10 of the loss",
                   "series": [{"name": "loss", "points": [[s, float(np.log10(max(v, 1e-14)))] for s, v in losses]}]}],
    }  # fmt: skip


def _find_equations(config: LearnDynamicsSettings, movement: np.ndarray, model_config: dict[str, Any], out: Path,
                    laws: tuple[str, ...]) -> dict[str, Any]:  # fmt: skip
    names = model_config["state"]
    found = dynamics.sindy(movement, model_config["span"], names, config.degree, config.threshold)
    lines = dynamics.written(found, names, config.degree)
    physics_model.save(out, {**model_config, "degree": config.degree, "found": found.tolist(), "equations": lines}, {})
    kept = int((found != 0).sum())
    return {
        "artifacts": {physics_model.KIND: str(out)},
        "summary": "; ".join(lines)[:500],
        "metrics": {"terms_kept": kept, "terms_tried": int(found.size), "recordings": len(movement)},
        "views": [{"viewer": "table", "title": "The equations it found", "columns": ["found"], "rows": [[line] for line in lines]},
                  {"viewer": "table", "title": "The equations that made the data", "columns": ["true"], "rows": [[law] for law in laws]}],
    }  # fmt: skip


def stage() -> PluginStage:
    networks = {"method": ["hamiltonian", "neural_ode"]}
    sindy = {"method": ["sindy"]}
    fields = [
        {"key": "method", "label": "Method", "type": "select", "default": "hamiltonian",
         "options": [{"value": k, "label": v} for k, v in dynamics.METHODS.items()]},
        {"key": "steps", "label": "Training steps", "type": "number", "min": 10, "max": 200000, "default": 1500, "showWhen": networks},
        {"key": "threshold", "label": "Drop terms smaller than", "type": "number", "min": 0, "max": 10, "step": 0.01, "default": 0.1,
         "showWhen": sindy},
    ]  # fmt: skip
    advanced = [
        {"key": "degree", "label": "Highest product of the state's parts", "type": "number", "min": 1, "max": 4, "default": 2, "showWhen": sindy},
        {"key": "unroll", "label": "Moments predicted in a row", "type": "number", "min": 1, "max": 32, "default": 4, "showWhen": networks},
        {"key": "hidden", "label": "Neurons per layer", "type": "number", "min": 4, "max": 512, "default": 64, "showWhen": networks},
        {"key": "layers", "label": "Layers", "type": "number", "min": 1, "max": 6, "default": 2, "showWhen": networks},
        {"key": "batch_size", "label": "Batch size", "type": "number", "min": 8, "max": 8192, "default": 256, "showWhen": networks},
        {"key": "learning_rate", "label": "Learning rate", "type": "number", "min": 0.00001, "max": 0.1, "step": 0.0001, "default": 0.003,
         "showWhen": networks},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
    ]  # fmt: skip
    return PluginStage(
        id="learn_dynamics", name="Learn the laws of motion", config=LearnDynamicsSettings, run=learn, fields=fields,
        advanced_fields=advanced, inputs=[StageInput("solutions_path", solutions.KIND, True)],
        produces=[physics_model.KIND], color=COLOR,
    )  # fmt: skip
