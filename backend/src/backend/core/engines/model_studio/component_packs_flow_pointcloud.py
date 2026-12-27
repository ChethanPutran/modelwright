"""Normalizing-flow and point-cloud component packs (d09 §9).

Flow layers return ``(out, logdet)`` where ``logdet`` is the per-sample log-determinant of the Jacobian ``[B]``, so a
graph can add them into a negative log-likelihood. Point-cloud layers work on ``[B, N, C]`` point sets (PointNet-style
shared MLP, max-pool over points, farthest-point sampling and kNN grouping). Helper sources are platform code in
``component_packs.HELPERS`` (plain torch, copied into generated files); parameters reach them only as literals.
"""

from __future__ import annotations

from collections.abc import Callable

import sympy as sp

from backend.core.engines.model_studio.component_packs import HELPERS
from backend.core.engines.model_studio.components import (
    COMPONENTS,
    Component,
    Inputs,
    Param,
    Params,
    PortSpec,
    Rule,
    expect_dim,
    expect_floating,
    expect_rank,
    register,
)
from backend.core.engines.model_studio.shapes import ShapeEnv, ShapeError, TensorType, fmt_shape

XYZ_CHANNELS = 3

HELPERS.update(
    {
        "MgirActNorm": '''class MgirActNorm(nn.Module):
    """Flow layer: per-feature affine y = x * exp(log_scale) + bias over [B, ..., D]; returns (y, logdet [B])."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = x[0].numel() // x.shape[-1]
        logdet = self.log_scale.sum() * positions
        return x * self.log_scale.exp() + self.bias, logdet.expand(x.shape[0])''',
        "MgirAffineCoupling": '''class MgirAffineCoupling(nn.Module):
    """Flow layer (RealNVP): the second half of [B, D] is scaled and shifted by a net of the first half.

    Returns (y, logdet [B]). The scale is tanh-bounded so the transform stays stable; invert with
    b = (y_b - t) * exp(-s)."""

    def __init__(self, features: int, hidden: int) -> None:
        super().__init__()
        self.split = features // 2
        self.net = nn.Sequential(
            nn.Linear(self.split, hidden), nn.ReLU(), nn.Linear(hidden, 2 * (features - self.split))
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = x[:, : self.split], x[:, self.split :]
        s, t = self.net(a).chunk(2, dim=-1)
        s = torch.tanh(s)
        return torch.cat([a, b * s.exp() + t], dim=-1), s.sum(dim=-1)''',
        "MgirInvertible1x1": '''class MgirInvertible1x1(nn.Module):
    """Flow layer (Glow): multiplies the features of [B, ..., D] by a learned square matrix, initialised orthogonal.

    Returns (y, logdet [B]) with logdet = positions * log|det W|."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linalg.qr(torch.randn(features, features))[0])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = x[0].numel() // x.shape[-1]
        logdet = torch.linalg.slogdet(self.weight)[1] * positions
        return x @ self.weight, logdet.expand(x.shape[0])''',
        "MgirSharedMLP": '''class MgirSharedMLP(nn.Module):
    """PointNet shared MLP: the same Linear (then optional BatchNorm over channels and ReLU) on every point of [B, N, C]."""

    def __init__(self, in_features: int, out_features: int, batch_norm: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.norm = nn.BatchNorm1d(out_features) if batch_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        if isinstance(self.norm, nn.BatchNorm1d):
            y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return torch.relu(y)''',
        "MgirFarthestPointSample": '''class MgirFarthestPointSample(nn.Module):
    """Farthest-point sampling of [B, N, 3] down to [B, M, 3]; starts from point 0, so it is deterministic."""

    def __init__(self, num_points: int) -> None:
        super().__init__()
        self.num_points = num_points

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        batch, count, _ = xyz.shape
        rows = torch.arange(batch, device=xyz.device)
        chosen = torch.zeros(batch, self.num_points, dtype=torch.long, device=xyz.device)
        nearest = torch.full((batch, count), float("inf"), device=xyz.device, dtype=xyz.dtype)
        current = torch.zeros(batch, dtype=torch.long, device=xyz.device)
        for i in range(self.num_points):
            chosen[:, i] = current
            distance = (xyz - xyz[rows, current].unsqueeze(1)).pow(2).sum(-1)
            nearest = torch.minimum(nearest, distance)
            current = nearest.argmax(dim=-1)
        return xyz[rows.unsqueeze(1), chosen]''',
        "MgirKNNGroup": '''class MgirKNNGroup(nn.Module):
    """Groups each point with its k nearest neighbours (itself included): [B, N, 3] and [B, N, C] -> [B, N, k, C + 3],
    the neighbour features concatenated with the neighbour offsets relative to the centre point."""

    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = k

    def forward(self, xyz: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        idx = torch.cdist(xyz, xyz).topk(self.k, dim=-1, largest=False).indices
        rows = torch.arange(xyz.shape[0], device=xyz.device).view(-1, 1, 1)
        offsets = xyz[rows, idx] - xyz.unsqueeze(2)
        return torch.cat([features[rows, idx], offsets], dim=-1)''',
    }
)


def _call(*ports: str) -> Callable[[Params, dict[str, str], str], str]:
    def call(p: Params, ins: dict[str, str], ref: str) -> str:
        return f"{ref}({', '.join(ins[name] for name in ports)})"

    return call


# ---- rules --------------------------------------------------------------------------------------------------------


def _flow_rule(label: str, min_rank: int, max_rank: int, param: str = "features") -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        if not min_rank <= x.rank <= max_rank:
            want = "[B, D]" if min_rank == max_rank else "[B, ..., D]"
            raise ShapeError("E-SHAPE-001", f"{label} needs input {want}, got {fmt_shape(x)}", port="x")
        expect_dim(env, x, -1, p[param], param, "x", label)
        return {"out": x, "logdet": x.with_shape([x.shape[0]])}

    return rule


def _shared_mlp(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_rank(x, (3,), "x", "[B, N, C]")
    expect_floating(x, "x", "Shared MLP")
    expect_dim(env, x, -1, p["in_features"], "in_features", "x", "Shared MLP")
    return {"out": x.with_shape([x.shape[0], x.shape[1], sp.Integer(p["out_features"])])}


def _max_pool(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_rank(x, (3,), "x", "[B, N, C]")
    expect_floating(x, "x", "Max-pool over points")
    return {"out": x.with_shape([x.shape[0], x.shape[2]])}


def _check_xyz(env: ShapeEnv, xyz: TensorType, label: str) -> None:
    expect_rank(xyz, (3,), "xyz", "[B, N, 3]")
    expect_floating(xyz, "xyz", label)
    if env.equal(xyz.shape[2], sp.Integer(XYZ_CHANNELS), f"{label} xyz channels") is False:
        raise ShapeError("E-SHAPE-002", f"xyz must be [B, N, 3]; got {fmt_shape(xyz)}", port="xyz")


def _check_at_most_points(env: ShapeEnv, xyz: TensorType, wanted: int, name: str, label: str) -> None:
    points = env.concrete(xyz.shape[1])
    if points is not None and wanted > points:
        raise ShapeError("E-SHAPE-002", f"{label} cannot take {wanted} ({name}) of only {points} points", port="xyz")


def _fps(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    xyz = i["xyz"]
    _check_xyz(env, xyz, "Farthest-point sampling")
    _check_at_most_points(env, xyz, p["num_points"], "num_points", "Farthest-point sampling")
    return {"out": xyz.with_shape([xyz.shape[0], sp.Integer(p["num_points"]), xyz.shape[2]])}


def _knn(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    xyz, feats = i["xyz"], i["features"]
    _check_xyz(env, xyz, "kNN grouping")
    expect_rank(feats, (3,), "features", "[B, N, C]")
    expect_floating(feats, "features", "kNN grouping")
    if env.equal(xyz.shape[1], feats.shape[1], "kNN grouping points") is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"xyz {fmt_shape(xyz)} and features {fmt_shape(feats)} differ in the number of points",
            port="features",
        )
    _check_at_most_points(env, xyz, p["k"], "k", "kNN grouping")
    return {"out": xyz.with_shape([xyz.shape[0], xyz.shape[1], sp.Integer(p["k"]), feats.shape[2] + XYZ_CHANNELS])}


# ---- components ---------------------------------------------------------------------------------------------------

CATEGORIES = [
    {"id": "flow", "label": "Normalizing flows", "icon": "exchange"},
    {"id": "pointcloud", "label": "Point clouds", "icon": "points"},
]

_FLOW_OUTPUTS = ["out", "logdet"]
_FLOW_COLOR = "#0d9488"
_POINT_COLOR = "#d97706"


def flow_pointcloud_components() -> list[Component]:
    def flow(
        name: str,
        label: str,
        summary: str,
        count: Callable[[Params], int],
        member: Callable[[Params], str],
        helper: str,
        rule: Rule,
        params: list[Param],
    ) -> Component:
        return Component(
            id=f"pack.flow.{name}",
            version=1,
            category="flow",
            label=label,
            summary=summary,
            inputs=[PortSpec("x", rank="[B, D]" if name == "AffineCoupling" else "[B, ..., D]")],
            outputs=_FLOW_OUTPUTS,
            params=params,
            rule=rule,
            count=count,
            member=member,
            call=_call("x"),
            helpers=(helper,),
            color=_FLOW_COLOR,
        )

    features = Param("features", "int", minimum=1, description="Features D", infer_from="x:-1")
    coupling_features = Param("features", "int", minimum=2, description="Features D", infer_from="x:-1")
    return [
        flow(
            "ActNorm",
            "ActNorm",
            "Per-feature scale and shift of a flow; outputs the transformed tensor and its log-determinant [B]",
            lambda p: 2 * p["features"],
            lambda p: f"MgirActNorm({p['features']})",
            "MgirActNorm",
            _flow_rule("ActNorm", 2, 4),
            [features],
        ),
        flow(
            "AffineCoupling",
            "Affine coupling",
            "RealNVP coupling layer on [B, D]: half the features are scaled and shifted by a net of the other half",
            lambda p: (
                (p["features"] // 2) * p["hidden"]
                + p["hidden"]
                + p["hidden"] * 2 * (p["features"] - p["features"] // 2)
                + 2 * (p["features"] - p["features"] // 2)
            ),
            lambda p: f"MgirAffineCoupling({p['features']}, {p['hidden']})",
            "MgirAffineCoupling",
            _flow_rule("Affine coupling", 2, 2),
            [coupling_features, Param("hidden", "int", default=64, minimum=1, description="Hidden width of the net")],
        ),
        flow(
            "Invertible1x1",
            "Invertible 1x1",
            "Glow-style learned square mixing of the features; outputs the result and its log-determinant [B]",
            lambda p: p["features"] ** 2,
            lambda p: f"MgirInvertible1x1({p['features']})",
            "MgirInvertible1x1",
            _flow_rule("Invertible 1x1", 2, 4),
            [features],
        ),
        Component(
            id="pack.pointcloud.SharedMLP",
            version=1,
            category="pointcloud",
            label="Shared MLP (per point)",
            summary="PointNet layer: one Linear with optional BatchNorm and ReLU applied to every point of [B, N, C]",
            inputs=[PortSpec("x", rank="[B, N, C]")],
            outputs=["out"],
            params=[
                Param("in_features", "int", minimum=1, description="Point features C", infer_from="x:-1"),
                Param("out_features", "int", minimum=1, description="Output features", suggested=64),
                Param("batch_norm", "bool", default=True, description="BatchNorm over the channels"),
            ],
            rule=_shared_mlp,
            count=lambda p: (
                p["in_features"] * p["out_features"]
                + p["out_features"]
                + (2 * p["out_features"] if p["batch_norm"] else 0)
            ),
            member=lambda p: (
                f"MgirSharedMLP({p['in_features']}, {p['out_features']}{'' if p['batch_norm'] else ', batch_norm=False'})"
            ),
            call=_call("x"),
            helpers=("MgirSharedMLP",),
            color=_POINT_COLOR,
            inline=["out_features"],
            docs_url="https://arxiv.org/abs/1612.00593",
        ),
        Component(
            id="pack.pointcloud.MaxPoolPoints",
            version=1,
            category="pointcloud",
            label="Max-pool over points",
            summary="Order-invariant global feature: the maximum over the N points of [B, N, C], giving [B, C]",
            inputs=[PortSpec("x", rank="[B, N, C]")],
            outputs=["out"],
            params=[],
            rule=_max_pool,
            call=lambda p, ins, ref: f"{ins['x']}.amax(dim=1)",
            color=_POINT_COLOR,
        ),
        Component(
            id="pack.pointcloud.FarthestPointSample",
            version=1,
            category="pointcloud",
            label="Farthest-point sampling",
            summary="Picks M well-spread points of [B, N, 3] (greedy farthest point, starting at point 0)",
            inputs=[PortSpec("xyz", rank="[B, N, 3]")],
            outputs=["out"],
            params=[Param("num_points", "int", minimum=1, description="Points M to keep", suggested=512)],
            rule=_fps,
            member=lambda p: f"MgirFarthestPointSample({p['num_points']})",
            call=_call("xyz"),
            helpers=("MgirFarthestPointSample",),
            color=_POINT_COLOR,
            inline=["num_points"],
        ),
        Component(
            id="pack.pointcloud.KNNGroup",
            version=1,
            category="pointcloud",
            label="kNN grouping",
            summary="Each point with its k nearest neighbours: xyz [B, N, 3] and features [B, N, C] to [B, N, k, C + 3] "
            "(neighbour features plus offsets from the centre)",
            inputs=[PortSpec("xyz", rank="[B, N, 3]"), PortSpec("features", rank="[B, N, C]")],
            outputs=["out"],
            params=[Param("k", "int", default=16, minimum=1, maximum=1024, description="Neighbours k")],
            rule=_knn,
            member=lambda p: f"MgirKNNGroup({p['k']})",
            call=_call("xyz", "features"),
            helpers=("MgirKNNGroup",),
            color=_POINT_COLOR,
            inline=["k"],
        ),
    ]


if "pack.flow.ActNorm@1" not in COMPONENTS:
    register(flow_pointcloud_components(), CATEGORIES)
