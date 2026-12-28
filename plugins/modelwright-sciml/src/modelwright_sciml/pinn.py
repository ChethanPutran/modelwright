"""Physics-informed networks: the training program ``physics_informed``, whose loss is made of derivatives.

The network maps a point (x, y, t) to the unknown u there. At random points its derivatives are taken by automatic
differentiation and put into the equation; how far the equation is from holding is the loss, so no solution is needed
to learn one. With measurements, coefficients of the equation can be unknown too, and are learned with the network.

The program trains any Model Studio graph with one input ``[B, coordinates]`` and one output ``[B, 1]`` on a folder
holding ``problem.json`` (``problem.py``). The training step runs it on a graph of the user's own; the "Solve an
equation" stage runs it on a small network it draws itself.

Options (the training step's "Program settings"): ``points`` (random points, default 8192), ``conditions`` (``exact``:
start and edges are built into the answer; ``learned``: they are part of the loss), ``condition_weight``,
``data_weight``, ``unknown`` (``alpha:0.2|c:1``: coefficients to find, each with a first guess).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.training.programs import ProgramContext, ProgramError, ProgramSetup, ProgramSpec
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, analyze
from modelwright_sciml import physics_model, problem, solutions
from modelwright_sciml.expressions import parse
from modelwright_sciml.problem import TIME, UNKNOWN, Problem

PROGRAM = "physics_informed"
SPEC = ProgramSpec(
    PROGRAM,
    "Physics-informed (solve an equation)",
    "The loss is how far the network's own derivatives are from obeying an equation",
    "modelwright_sciml.pinn:PhysicsInformedProgram",
)
CONDITION_POINTS = 256  # at the start and at the edges, per step, when the conditions are learned
MEASUREMENTS = 4096  # taken from the solutions
MEASUREMENT_BATCH = 512
COEFFICIENT_SPEED = 5.0  # an unknown coefficient learns faster than the weights, or the first guess lingers
CHECK_POINTS = 2048
START_SPEED = {False: 20.0, True: 2.0}  # by whether the equation has u_tt
METHOD = "pinn"


class PhysicsNet(nn.Module):
    """The network's answer at physical points: coordinates scaled to -1..1, conditions built in when ``exact``."""

    def __init__(self, net: nn.Module, stated: Problem, exact: bool, unknown: dict[str, float]) -> None:
        super().__init__()
        self.net, self.problem, self.exact = net, stated, exact
        low, high = zip(*(stated.coordinates[n] for n in stated.names), strict=True)
        self.register_buffer("low", torch.tensor(low), persistent=False)
        self.register_buffer("high", torch.tensor(high), persistent=False)
        self.guess = dict(unknown)
        # a coefficient is its first guess times e**(speed*s), so it keeps its sign and any size is as easy to reach
        self.unknown = nn.ParameterDict({name: nn.Parameter(torch.zeros(())) for name in unknown})

    def coefficients(self) -> dict[str, Any]:
        found = {name: self.guess[name] * torch.exp(COEFFICIENT_SPEED * s) for name, s in self.unknown.items()}
        return {**self.problem.coefficients, **found}

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        low, high = self.low, self.high
        assert isinstance(low, torch.Tensor) and isinstance(high, torch.Tensor)
        raw: torch.Tensor = self.net(2 * (points - low) / (high - low) - 1)[:, 0]
        return self._with_conditions(points, raw) if self.exact else raw

    def _with_conditions(self, points: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        """Edges and start hold whatever the network says: its part is multiplied by something zero there."""
        p = self.problem
        at = dict(zip(p.names, points.unbind(1), strict=True))
        factor = torch.ones_like(raw)
        known = torch.zeros_like(raw)
        if p.boundary.strip():
            for name in p.space:
                a, b = p.coordinates[name]
                factor = factor * 4 * (at[name] - a) * (b - at[name]) / (b - a) ** 2
            known = known + value(p.boundary, at, raw)
        if p.has_time:
            since = at[TIME] - p.coordinates[TIME][0]
            # 0 at the start and soon 1: with plain t the network would have to be huge near the start
            grown = 1 - torch.exp(
                -START_SPEED[p.second_in_time] * since / (p.coordinates[TIME][1] - p.coordinates[TIME][0])
            )
            begin = {**at, TIME: torch.full_like(raw, p.coordinates[TIME][0])}
            known = known + value(p.initial, at, raw)
            if p.boundary.strip():
                known = known - value(p.boundary, begin, raw)
            if p.second_in_time:
                known = known + since * value(p.initial_rate or "0", at, raw)
                factor = factor * grown**2
            else:
                factor = factor * grown
        return known + factor * raw


def value(text: str, at: dict[str, torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    """An expression of the coordinates at each point."""
    result = parse(text, list(at)).evaluate(at, torch)
    return result if isinstance(result, torch.Tensor) else torch.full_like(like, float(result))


def differentiate(
    u: torch.Tensor, at: dict[str, torch.Tensor], by: str, known: dict[str, torch.Tensor]
) -> torch.Tensor:
    """The derivative of ``u`` by the coordinates ``by`` (``xx``), reusing the ones in ``known``."""
    if not by:
        return u
    if by not in known:
        lower = differentiate(u, at, by[:-1], known)
        grad = None
        if lower.requires_grad:
            (grad,) = torch.autograd.grad(lower.sum(), at[by[-1]], create_graph=True, allow_unused=True)
        known[by] = torch.zeros_like(u) if grad is None else grad
    return known[by]


def residual(
    model: PhysicsNet, points: torch.Tensor, forward: nn.Module | None = None
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """How far the equation is from holding at each point (left side minus right side), and the derivatives used."""
    p = model.problem
    with torch.enable_grad():
        at = {name: points[:, i].detach().requires_grad_() for i, name in enumerate(p.names)}
        u = (forward or model)(torch.stack(list(at.values()), dim=1))
        known: dict[str, torch.Tensor] = {}
        values: dict[str, Any] = {**at, UNKNOWN: u, **model.coefficients()}
        for name in p.residual.names:
            if name not in values:
                values[name] = differentiate(u, at, "".join(sorted(name.partition("_")[2])), known)
        left = p.residual.evaluate(values, torch)
    return left, known


def random_points(stated: Problem, count: int, generator: torch.Generator) -> torch.Tensor:
    low, high = (torch.tensor(v) for v in zip(*(stated.coordinates[n] for n in stated.names), strict=True))
    return low + (high - low) * torch.rand(count, len(stated.names), generator=generator)


def parse_unknown(text: str) -> dict[str, float]:
    """``alpha:0.2|c:1`` as the first guess of each unknown coefficient."""
    guesses: dict[str, float] = {}
    for part in (p.strip() for p in text.split("|") if p.strip()):
        name, _, number = part.partition(":")
        try:
            guesses[name.strip()] = float(number)
        except ValueError:
            guesses[name.strip()] = math.nan
        if not math.isfinite(guesses[name.strip()]) or guesses[name.strip()] == 0:
            raise ProgramError(f"write the unknown coefficient {part!r} with a first guess that is not 0, as alpha:0.2")
    return guesses


class PhysicsInformedProgram:
    """The loop program (``ml/training/programs.py``) of physics-informed networks."""

    model: PhysicsNet
    source: str

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        options = ctx.params.options
        folder = Path(ctx.params.dataset_path)
        try:
            stated = problem.read(folder)
        except ValueError as exc:
            raise ProgramError(str(exc)) from exc
        conditions = str(options.get("conditions", "exact"))
        if conditions not in ("exact", "learned"):
            raise ProgramError("conditions is exact or learned")
        if (
            conditions == "exact"
            and stated.second_in_time
            and TIME in parse(stated.boundary or "0", stated.names).names
        ):
            raise ProgramError("an edge value that changes with time cannot be built into an equation with u_tt; set "
                               "conditions to learned")  # fmt: skip
        unknown = parse_unknown(str(options.get("unknown", "")))
        missing = sorted(set(unknown) - set(stated.coefficients))
        if missing:
            raise ProgramError(
                f"the equation has no coefficient {missing[0]!r}; it has {', '.join(stated.coefficients) or 'none'}"
            )
        self.condition_weight = float(options.get("condition_weight", 10.0))
        self.data_weight = float(options.get("data_weight", 1.0 if unknown else 0.0))
        if unknown and self.data_weight <= 0:
            raise ProgramError("unknown coefficients are found from measurements; set data_weight above 0")
        self.model = PhysicsNet(self._graph(ctx, len(stated.names)), stated, conditions == "exact", unknown)
        self.generator = torch.Generator().manual_seed(ctx.params.seed)
        self.data = self._measurements(folder, stated) if self.data_weight > 0 else None
        self.data_spread = max(float(self.data[1].var()), 1e-12) if self.data else 1.0
        self.check = random_points(stated, CHECK_POINTS, torch.Generator().manual_seed(ctx.params.seed + 1))
        self._require_curvature()
        points = random_points(stated, max(64, int(options.get("points", 8192))), self.generator)
        return ProgramSetup(self.model, torch.utils.data.TensorDataset(points), self.check)

    def _graph(self, ctx: ProgramContext, size: int) -> nn.Module:
        a = analyze(ModelPackage.model_validate(ctx.params.package))
        if a.errors or a.definition is None:
            raise ProgramError(f"The graph has errors: {a.errors[0].message if a.errors else 'it is missing'}")
        d = a.definition
        if len(d.inputs) != 1 or len(d.outputs) != 1:
            raise ProgramError("A physics-informed graph has one input (the point) and one output (u)")
        shape = [a.env.concrete(s) for s in a.types[(GRAPH_IN, d.inputs[0].name)].shape]
        out = [a.env.concrete(s) for s in a.types[a.output_sources[d.outputs[0].name].key].shape]
        if shape[1:] != [size] or out[-1] != 1:
            raise ProgramError(f"This equation needs a graph from [B, {size}] (its coordinates) to [B, 1] (u)")
        module, self.source = build_module(a)
        net: nn.Module = module.build_model()
        return net

    def _measurements(self, folder: Path, stated: Problem) -> tuple[torch.Tensor, torch.Tensor]:
        """Random points of the first case with the (noisy) value measured there."""
        try:
            meta, _, observed = solutions.read(folder)
        except ValueError as exc:
            raise ProgramError(f"learning from measurements needs them: {exc}") from exc
        axes = [np.asarray(meta.axes[n]) for n in stated.space]
        field = np.moveaxis(observed[0, :, 0], 0, -1)  # [space..., time]
        rng = np.random.default_rng(0)
        picks = [rng.integers(0, size, MEASUREMENTS) for size in field.shape]
        where = np.stack([axis[i] for axis, i in zip([*axes, np.asarray(meta.times)], picks, strict=True)], axis=1)
        return torch.from_numpy(where.astype(np.float32)), torch.from_numpy(field[tuple(picks)].astype(np.float32))

    def _require_curvature(self) -> None:
        """ReLU networks are straight pieces: their second derivatives are zero, and nothing would be learned."""
        plain = PhysicsNet(self.model.net, self.model.problem, False, self.model.guess)
        _, known = residual(plain, self.check[:64])
        flat = [by for by, d in known.items() if len(by) > 1 and not d.detach().any()]
        if flat:
            raise ProgramError(f"The graph's derivative {UNKNOWN}_{flat[0]} is zero everywhere: use smooth activations "
                               "(Tanh, GELU or SiLU) instead of ReLU")  # fmt: skip

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        device = ctx.device
        left, _ = residual(self.model, batch[0].to(device), model)
        equation = (left**2).mean()
        loss, parts = equation, {"equation": float(equation.detach())}
        if not self.model.exact:
            conditions = self._condition_loss(model, device)
            loss = loss + self.condition_weight * conditions
            parts["conditions"] = float(conditions.detach())
        if self.data is not None:
            picks = torch.randint(len(self.data[0]), (MEASUREMENT_BATCH,), generator=self.generator)
            misfit = ((model(self.data[0][picks].to(device)) - self.data[1][picks].to(device)) ** 2).mean()
            misfit = misfit / self.data_spread  # so that small and large quantities weigh the same
            loss = loss + self.data_weight * misfit
            parts["measurements"] = float(misfit.detach())
        return loss, {**parts, **self._found()}

    def _found(self) -> dict[str, float]:
        return {name: float(self.model.coefficients()[name].detach()) for name in self.model.guess}

    def _condition_loss(self, model: nn.Module, device: torch.device) -> torch.Tensor:
        p = self.model.problem
        total = torch.zeros((), device=device)
        if p.has_time:
            points = random_points(p, CONDITION_POINTS, self.generator)
            points[:, -1] = p.coordinates[TIME][0]
            at = {n: c.requires_grad_() for n, c in zip(p.names, points.to(device).unbind(1), strict=True)}
            u = model(torch.stack(list(at.values()), dim=1))
            total = total + ((u - value(p.initial, at, u)) ** 2).mean()
            if p.second_in_time:
                rate = differentiate(u, at, TIME, {})
                total = total + ((rate - value(p.initial_rate or "0", at, u)) ** 2).mean()
        if p.boundary.strip() and p.space:
            points = random_points(p, CONDITION_POINTS, self.generator)
            side = torch.randint(2 * len(p.space), (CONDITION_POINTS,), generator=self.generator)
            for i, name in enumerate(p.space):
                for j, edge in enumerate(p.coordinates[name]):
                    points[side == 2 * i + j, i] = edge
            points = points.to(device)
            u = model(points)
            total = total + ((u - value(p.boundary, dict(zip(p.names, points.unbind(1), strict=True)), u)) ** 2).mean()
        return total

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        left, _ = residual(self.model, val_set.to(ctx.device))
        return {"equation": float((left.detach() ** 2).mean())}

    def state_dict(self) -> dict[str, Any]:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "generator" in state:
            self.generator.set_state(state["generator"].cpu())

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        found, package = self._found(), ModelPackage.model_validate(ctx.params.package)
        config = {"method": METHOD, "system": self.model.problem.system, "problem": self.model.problem.model_dump(mode="json"),
                  "exact": self.model.exact, "guess": self.model.guess, "found": found}  # fmt: skip
        physics_model.save(out_dir, config, weights)
        (out_dir / graph_runtime.MODEL_FILE).write_text(self.source, encoding="utf-8")
        (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2), encoding="utf-8")
        (out_dir / graph_runtime.SPEC_FILE).write_text(json.dumps({"kind": PROGRAM}, indent=2), encoding="utf-8")
        return {"model_format": graph_runtime.FORMAT, "graph_revision": content_hash(package), "data_kind": PROGRAM,
                "coefficients_found": found}  # fmt: skip


def load(folder: Path) -> PhysicsNet:
    config = physics_model.read_config(folder)
    model = PhysicsNet(
        graph_runtime.build_model(folder), Problem.model_validate(config["problem"]), config["exact"], config["guess"]
    )
    physics_model.load_weights(folder, model)
    return model


def network(name: str, inputs: int, width: int, layers: int) -> dict[str, Any]:
    """A small smooth network as a Model Studio package: ``point`` [B, inputs] to ``u`` [B, 1]."""
    nodes: list[dict[str, Any]] = []
    size = inputs
    for i in range(1, layers + 1):
        nodes.append(
            {
                "id": f"fc{i}",
                "uid": f"fc{i}",
                "op": "core.nn.Linear@1",
                "params": {"in_features": size, "out_features": width},
            }
        )
        nodes.append({"id": f"act{i}", "uid": f"act{i}", "op": "core.act.Tanh@1", "params": {}})
        size = width
    nodes.append(
        {"id": "head", "uid": "head", "op": "core.nn.Linear@1", "params": {"in_features": size, "out_features": 1}}
    )
    chain = ["$in:point", *(f"{n['id']}:out" for n in nodes)]
    edges = [{"src": chain[i], "dst": f"{n['id']}:x"} for i, n in enumerate(nodes)] + [
        {"src": chain[-1], "dst": "$out:u"}
    ]
    order = ["$in:point", *(n["id"] for n in nodes), "$out:u"]
    return {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": name,
        "symbols": {"B": {"kind": "batch", "min": 1, "example": 8}},
        "definitions": {
            "Model": {
                "doc": f"A physics-informed network: a point ({inputs} coordinates, scaled to -1..1) in, the unknown u there out.",
                "inputs": [{"name": "point", "type": {"dtype": "float32", "shape": ["B", inputs]}}],
                "outputs": [{"name": "u"}],
                "nodes": nodes,
                "edges": edges,
            }
        },
        "submodels": {"model": {"definition": "Model"}},
        "layout": {"Model": {n: [0, 110 * i] for i, n in enumerate(order)}},
    }
