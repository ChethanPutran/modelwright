"""The "Learn a simulator" stage: a neural operator learned from simulated fields, a fast stand-in for the solver."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_sciml import operators, physics_model, solutions
from modelwright_sciml.simulate import COLOR, wait_or_stop

HELD_OUT = 0.1  # of the cases, to watch the error on


class LearnOperatorSettings(BaseModel):
    solutions_path: str = ""  # filled from the step before it
    method: Literal["fno", "deeponet"] = "fno"
    epochs: int = Field(30, ge=1, le=5000)
    batch_size: int = Field(32, ge=1, le=1024)
    learning_rate: float = Field(2e-3, gt=0, le=0.1)
    width: int = Field(32, ge=4, le=512)
    modes: int = Field(12, ge=1, le=64, description="FNO: frequencies kept on each axis")
    layers: int = Field(4, ge=1, le=8)
    unroll: int = Field(2, ge=1, le=8, description="moments predicted in a row while learning")
    seed: int = Field(0, ge=0, le=2**31 - 1)


def learn(config: LearnOperatorSettings, context: StageContext) -> dict[str, Any]:
    if not config.solutions_path:
        raise ValueError("no solutions to learn from: connect a Simulate physics step")
    meta, _, observed = solutions.read(Path(config.solutions_path))
    system = meta.spec
    if system.kind != "field":
        raise ValueError(f"{system.label} has no field; learn it with Learn the laws of motion")
    cases, moments, resolution = len(observed), observed.shape[1], observed.shape[-1]
    held = max(1, round(cases * HELD_OUT))
    if cases <= held or moments <= config.unroll:
        raise ValueError("there are too few cases or moments to learn from; simulate at least 2 cases")
    dims = len(system.space)
    modes = min(config.modes, operators.padded(resolution) // 2)
    model_config = {"method": config.method, "system": system.id, "coefficients": meta.coefficients, "resolution": resolution,
                    "span": meta.times[1] - meta.times[0], "moments": moments, "channels": len(system.state), "dims": dims,
                    "width": config.width, "modes": modes, "layers": config.layers}  # fmt: skip
    torch.manual_seed(config.seed)
    device = physics_model.device()
    net = operators.build(model_config)
    data = torch.from_numpy(observed)
    grid = tuple(range(3, 3 + dims))
    train, check = data[:-held], data[-held:].to(device)
    net.scale.copy_(train.std(dim=(0, 1, *grid)).clamp_min(1e-6))  # type: ignore[operator]
    net.change.copy_((train[:, 1:] - train[:, :-1]).std(dim=(0, 1, *grid)).clamp_min(1e-6))  # type: ignore[operator]
    net, train = net.to(device), train.to(device)
    size = net.scale.view(1, -1, *([1] * dims))  # type: ignore[operator]
    starts = torch.cartesian_prod(torch.arange(len(train)), torch.arange(moments - config.unroll))
    batches = -(-len(starts) // config.batch_size)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs * batches)
    generator = torch.Generator().manual_seed(config.seed)
    losses: list[list[float]] = []
    errors: list[list[float]] = []
    for epoch in range(1, config.epochs + 1):
        net.train()
        total = 0.0
        for picks in starts[torch.randperm(len(starts), generator=generator)].split(config.batch_size):
            wait_or_stop(context.hooks, "learning a simulator")
            case, moment = picks.T.to(device)
            state, loss = train[case, moment], torch.zeros((), device=device)
            for k in range(1, config.unroll + 1):
                state = net(state)
                loss = loss + (((state - train[case, moment + k]) / size) ** 2).mean() / config.unroll
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(picks)
        net.eval()
        with torch.no_grad():
            after = net(check[:, :-1].flatten(0, 1))
        error = float((after - check[:, 1:].flatten(0, 1)).norm() / check[:, 1:].norm())
        losses.append([epoch, total / len(starts)])
        errors.append([epoch, error])
        context.hooks.report(100 * epoch / config.epochs, f"Epoch {epoch} of {config.epochs}: {error:.2%} off after one moment",
                             {"loss": losses[-1][1], "one_moment_error": error})  # fmt: skip
    out = context.output_dir / physics_model.KIND
    physics_model.save(out, model_config, net.state_dict())
    metrics = {"one_moment_error": round(errors[-1][1], 6), "cases": len(train),
               "parameters": sum(p.numel() for p in net.parameters())}  # fmt: skip
    return {
        "artifacts": {physics_model.KIND: str(out)},
        "summary": f"{operators.METHODS[config.method]} of {system.label.lower()} from {len(train)} cases: "
        f"{errors[-1][1]:.2%} off after one moment, on cases it did not see",
        "metrics": metrics,
        "views": [{"viewer": "chart", "title": "Error after one moment, on cases it did not see", "x_label": "Epoch",
                   "y_label": "Relative error", "series": [{"name": "error", "points": errors}]},
                  {"viewer": "chart", "title": "Loss per epoch", "x_label": "Epoch", "y_label": "log10 of the loss",
                   "series": [{"name": "loss", "points": [[e, float(np.log10(max(v, 1e-12)))] for e, v in losses]}]}],
    }  # fmt: skip


def stage() -> PluginStage:
    fields = [
        {"key": "method", "label": "Method", "type": "select", "default": "fno",
         "options": [{"value": k, "label": v} for k, v in operators.METHODS.items()]},
        {"key": "epochs", "label": "Epochs", "type": "number", "min": 1, "max": 5000, "default": 30},
    ]  # fmt: skip
    advanced = [
        {"key": "width", "label": "Width", "type": "number", "min": 4, "max": 512, "default": 32},
        {"key": "modes", "label": "Frequencies kept", "type": "number", "min": 1, "max": 64, "default": 12, "showWhen": {"method": ["fno"]}},
        {"key": "layers", "label": "Layers", "type": "number", "min": 1, "max": 8, "default": 4},
        {"key": "unroll", "label": "Moments predicted in a row", "type": "number", "min": 1, "max": 8, "default": 2,
         "helperText": "More makes long predictions steadier and training slower"},
        {"key": "batch_size", "label": "Batch size", "type": "number", "min": 1, "max": 1024, "default": 32},
        {"key": "learning_rate", "label": "Learning rate", "type": "number", "min": 0.00001, "max": 0.1, "step": 0.0001, "default": 0.002},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
    ]  # fmt: skip
    return PluginStage(
        id="learn_operator", name="Learn a simulator", config=LearnOperatorSettings, run=learn, fields=fields,
        advanced_fields=advanced, inputs=[StageInput("solutions_path", solutions.KIND, True)],
        produces=[physics_model.KIND], color=COLOR,
    )  # fmt: skip
