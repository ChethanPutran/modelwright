"""Components that turn pictures, clips and sound into tokens: the finite scalar quantizer."""

from __future__ import annotations

import sympy as sp

from backend.core.engines.model_studio.component_packs import HELPERS
from backend.core.engines.model_studio.component_packs_language import _call
from backend.core.engines.model_studio.components import (
    COMPONENTS,
    Component,
    Inputs,
    Param,
    Params,
    PortSpec,
    expect_dim,
    expect_floating,
    register,
)
from backend.core.engines.model_studio.shapes import ShapeEnv, ShapeError, TensorType, fmt_shape

HELPERS.update(
    {
        "MgirFiniteScalarQuantizer": '''class MgirFiniteScalarQuantizer(nn.Module):
    """Finite scalar quantization: every channel of [B, D, ...] is squeezed into [-1, 1] and rounded to one of ``levels``
    values, so a position holds one of levels ** D tokens. Gradients pass the rounding unchanged."""

    def __init__(self, channels: int, levels: int) -> None:
        super().__init__()
        self.levels, self.vocabulary = levels, levels**channels
        self.register_buffer("places", levels ** torch.arange(channels), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        steps = torch.sigmoid(x) * (self.levels - 1)
        digits = steps + (steps.round() - steps).detach()
        codes = (digits.detach().round().long().movedim(1, -1) * self.places).sum(-1)
        return digits / (self.levels - 1) * 2 - 1, codes

    def values(self, codes: torch.Tensor) -> torch.Tensor:
        """The channels [B, D, ...] of tokens [B, ...]."""
        digits = codes.unsqueeze(-1) // self.places % self.levels
        return digits.movedim(-1, 1).float() / (self.levels - 1) * 2 - 1''',
    }
)

MOST_TOKENS = 65_536


def _finite_scalar(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_floating(x, "x", "Finite scalar quantizer")
    if x.rank < 2:  # noqa: PLR2004
        raise ShapeError("E-SHAPE-001", f"The quantizer needs [B, D, ...], but x is {fmt_shape(x)}", port="x")
    expect_dim(env, x, 1, p["channels"], "channels", "x", "Finite scalar quantizer")
    return {"out": x, "codes": TensorType("int64", (x.shape[0], *(sp.sympify(d) for d in x.shape[2:])))}


def token_components() -> list[Component]:
    return [
        Component(
            id="pack.quant.FiniteScalar",
            version=1,
            category="generative",
            label="Finite scalar quantizer",
            summary="Rounds every channel of [B, D, ...] to a few levels: levels ** D different tokens, no codebook to learn",
            inputs=[PortSpec("x", rank="[B, D, ...]")],
            outputs=["out", "codes"],
            params=[
                Param("channels", "int", minimum=1, maximum=16, description="Channels D", infer_from="x:1"),
                Param("levels", "int", default=5, minimum=2, maximum=16, description="Values a channel can take"),
            ],
            rule=_finite_scalar,
            member=lambda p: f"MgirFiniteScalarQuantizer({p['channels']}, {p['levels']})",
            call=_call("x"),
            checks=[
                (
                    lambda p: p["levels"] ** p["channels"] <= MOST_TOKENS,
                    f"levels ** channels must be at most {MOST_TOKENS} tokens",
                    "levels",
                )
            ],
            helpers=("MgirFiniteScalarQuantizer",),
            docs_url="https://arxiv.org/abs/2309.15505",
            color="#7c3aed",
            inline=["channels", "levels"],
        ),
    ]


if "pack.quant.FiniteScalar@1" not in COMPONENTS:
    register(token_components(), [])
