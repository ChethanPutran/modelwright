"""Normalizing-flow component pack (d09 §9).

Flow layers return ``(out, logdet)`` where ``logdet`` is the per-sample log-determinant of the Jacobian ``[B]``, so a
graph can add them into a negative log-likelihood. Helper sources are platform code in ``component_packs.HELPERS``
(plain torch, copied into generated files); parameters reach them only as literals. The point-cloud layers are the
``modelwright-3d`` plugin.
"""

from __future__ import annotations

from collections.abc import Callable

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
    register,
)
from backend.core.engines.model_studio.shapes import ShapeEnv, ShapeError, TensorType, fmt_shape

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


# ---- components ---------------------------------------------------------------------------------------------------

CATEGORIES = [
    {"id": "flow", "label": "Normalizing flows", "icon": "exchange"},
]

_FLOW_OUTPUTS = ["out", "logdet"]
_FLOW_COLOR = "#0d9488"


def flow_components() -> list[Component]:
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
    ]


if "pack.flow.ActNorm@1" not in COMPONENTS:
    register(flow_components(), CATEGORIES)
