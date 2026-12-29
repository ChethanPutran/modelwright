"""Components of diffusion models and autoencoders: the timestep embedding, the DiT blocks with adaLN-Zero conditioning
(Peebles and Xie 2022, arXiv 2212.09748), the sampling step of a VAE and its KL term. Parameters reach the helper classes
only as literals."""

from __future__ import annotations

import sympy as sp

from backend.core.engines.model_studio.component_packs import _same_shape
from backend.core.engines.model_studio.component_packs_language import _call, _mha, _sequence
from backend.core.engines.model_studio.component_packs_modern import _heads, _heads_checks, _width
from backend.core.engines.model_studio.components import (
    Component,
    Inputs,
    Param,
    Params,
    PortSpec,
    expect_dim,
    expect_floating,
    expect_rank,
)
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL, ShapeEnv, ShapeError, TensorType, fmt_shape

CATEGORIES = [{"id": "generative", "label": "Generative (diffusion, VAE)", "icon": "generators"}]
VISION_COLOR = "#7c3aed"
MODULATIONS = 6  # shift, scale and gate of the two branches of a DiT block

HELPERS: dict[str, str] = {
    "MgirTimestepEmbedding": '''class MgirTimestepEmbedding(nn.Module):
    """Sinusoidal embedding of diffusion timesteps [B] followed by an MLP, giving [B, hidden]."""

    def __init__(self, dim: int, hidden: int, max_period: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = float(max_period)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = self.max_period ** (-torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1))
        args = t.float().unsqueeze(-1) * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            emb = nn.functional.pad(emb, (0, 1))
        return self.mlp(emb)''',
    "MgirReparameterize": '''class MgirReparameterize(nn.Module):
    """VAE sampling z = mu + sigma * eps while training; the mean at evaluation."""

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)''',
    "MgirDiTBlock": '''class MgirDiTBlock(nn.Module):
    """Diffusion Transformer block with adaLN-Zero: the condition [B, D] sets the shift, scale and gate of the
    attention and feed-forward branches over tokens [B, N, D]. The gates start at zero, so a new block is the
    identity."""

    def __init__(self, d_model: int, num_heads: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = MgirAttention(d_model, num_heads, num_heads)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))
        self.modulation = nn.Linear(d_model, 6 * d_model)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.modulation(nn.functional.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
        )
        x = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)''',
    "MgirLoopedDiT": '''class MgirLoopedDiT(nn.Module):
    """Diffusion Transformer blocks applied ``loops`` times with the same weights over tokens [B, N, D]; the tokens that
    came in are added again before every later pass. A learned vector per pass tells the blocks how far they are."""

    def __init__(self, d_model: int, num_heads: int, hidden: int, layers: int, loops: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(MgirDiTBlock(d_model, num_heads, hidden) for _ in range(layers))
        self.passes = nn.Parameter(torch.zeros(loops, d_model))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        state = x
        for number, step in enumerate(self.passes):
            if number:
                state = state + x
            for block in self.blocks:
                state = block(state, cond + step)
        return state''',
}


def _timestep(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    t = i["t"]
    expect_rank(t, (1,), "t", "[B]")
    if t.dtype not in FLOATING | INTEGRAL:
        raise ShapeError("E-DTYPE-001", f"Timesteps must be numbers, got {t.dtype}", port="t")
    return {"out": t.with_shape([t.shape[0], sp.Integer(p["hidden"])], "float32")}


def _reparameterize(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    mu, logvar = i["mu"], i["logvar"]
    expect_floating(mu, "mu", "Reparameterize")
    expect_floating(logvar, "logvar", "Reparameterize")
    _same_shape(env, mu, logvar, "Reparameterize", "logvar")
    return {"out": mu}


def _gaussian_kl(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    mu, logvar = i["mu"], i["logvar"]
    expect_floating(mu, "mu", "Gaussian KL")
    expect_floating(logvar, "logvar", "Gaussian KL")
    if mu.rank < 1:
        raise ShapeError("E-SHAPE-001", "Gaussian KL needs at least [B, Z] inputs", port="mu")
    _same_shape(env, mu, logvar, "Gaussian KL", "logvar")
    return {"out": mu.with_shape([])}


def _dit(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x, cond = i["x"], i["cond"]
    _sequence(x, "x", p["d_model"], "d_model", "DiT block", env)
    expect_floating(cond, "cond", "DiT block")
    expect_rank(cond, (2,), "cond", "[B, D]")
    expect_dim(env, cond, -1, p["d_model"], "d_model", "cond", "DiT block")
    if env.equal(x.shape[0], cond.shape[0], "DiT batch") is False:
        raise ShapeError("E-SHAPE-002", f"x is {fmt_shape(x)} but cond is {fmt_shape(cond)}", port="cond")
    return {"out": x}


def _dit_count(p: Params) -> int:
    d, h = int(p["d_model"]), int(p["hidden"])
    return _mha(d, d, True) + 2 * d * h + h + d + MODULATIONS * d * d + MODULATIONS * d


def _looped_dit_count(p: Params) -> int:
    return int(p["layers"]) * _dit_count(p) + int(p["loops"]) * int(p["d_model"])


def generative_components() -> list[Component]:
    return [
        Component(
            id="pack.diffusion.TimestepEmbedding",
            version=1,
            category="generative",
            label="Timestep embedding",
            summary="Sinusoidal embedding of diffusion timesteps [B] plus an MLP, giving [B, hidden]",
            inputs=[PortSpec("t", dtype="any", rank="[B]")],
            outputs=["out"],
            params=[
                Param("dim", "int", default=128, minimum=2, description="Sinusoidal features"),
                Param("hidden", "int", minimum=1, description="Output width", suggested=256),
            ],
            rule=_timestep,
            count=lambda p: p["dim"] * p["hidden"] + p["hidden"] + p["hidden"] * p["hidden"] + p["hidden"],
            member=lambda p: f"MgirTimestepEmbedding({p['dim']}, {p['hidden']})",
            call=_call("t"),
            helpers=("MgirTimestepEmbedding",),
            helper_sources={"MgirTimestepEmbedding": HELPERS["MgirTimestepEmbedding"]},
            color="#7c3aed",
            inline=["hidden"],
        ),
        Component(
            id="pack.vae.Reparameterize",
            version=1,
            category="generative",
            label="Reparameterize",
            summary="VAE latent sample z = mu + exp(logvar / 2) * noise while training; mu at evaluation",
            inputs=[PortSpec("mu", rank="[B, Z]"), PortSpec("logvar", rank="[B, Z]")],
            outputs=["out"],
            params=[],
            rule=_reparameterize,
            member=lambda p: "MgirReparameterize()",
            call=_call("mu", "logvar"),
            helpers=("MgirReparameterize",),
            helper_sources={"MgirReparameterize": HELPERS["MgirReparameterize"]},
            color="#7c3aed",
        ),
        Component(
            id="pack.vae.GaussianKL",
            version=1,
            category="generative",
            label="Gaussian KL",
            summary="KL divergence of N(mu, exp(logvar)) from N(0, 1), summed over Z and averaged over the batch",
            inputs=[PortSpec("mu", rank="[B, Z]"), PortSpec("logvar", rank="[B, Z]")],
            outputs=["out"],
            params=[],
            rule=_gaussian_kl,
            call=lambda p, ins, ref: (
                f"(-0.5 * (1 + {ins['logvar']} - {ins['mu']}.pow(2) - {ins['logvar']}.exp()).sum(-1)).mean()"
            ),
            color="#be123c",
        ),
        Component(
            id="pack.diffusion.DiTBlock",
            version=1,
            category="generative",
            label="DiT block",
            summary="Transformer block over tokens [B, N, D] conditioned by a vector [B, D] through adaLN-Zero",
            inputs=[PortSpec("x", rank="[B, N, D]"), PortSpec("cond", rank="[B, D]")],
            outputs=["out"],
            params=[
                _width(),
                _heads(),
                Param("hidden", "int", minimum=1, description="Feed-forward width", suggested=512),
            ],
            rule=_dit,
            count=_dit_count,
            member=lambda p: f"MgirDiTBlock({p['d_model']}, {p['num_heads']}, {p['hidden']})",
            call=_call("x", "cond"),
            checks=_heads_checks(rotary=False),
            helpers=("MgirAttention", "MgirDiTBlock"),
            helper_sources={"MgirDiTBlock": HELPERS["MgirDiTBlock"]},
            docs_url="https://arxiv.org/abs/2212.09748",
            color=VISION_COLOR,
            inline=["num_heads"],
        ),
        Component(
            id="pack.diffusion.LoopedDiT",
            version=1,
            category="generative",
            label="Looped DiT",
            summary="DiT blocks applied several times with the same weights over tokens [B, N, D], conditioned by [B, D]",
            inputs=[PortSpec("x", rank="[B, N, D]"), PortSpec("cond", rank="[B, D]")],
            outputs=["out"],
            params=[
                _width(),
                _heads(),
                Param("hidden", "int", minimum=1, description="Feed-forward width", suggested=512),
                Param("layers", "int", default=1, minimum=1, maximum=64, description="Blocks in one loop"),
                Param("loops", "int", default=4, minimum=1, maximum=64, description="Passes through the blocks"),
            ],
            rule=_dit,
            count=_looped_dit_count,
            member=lambda p: (
                f"MgirLoopedDiT({p['d_model']}, {p['num_heads']}, {p['hidden']}, layers={p['layers']}, loops={p['loops']})"
            ),
            call=_call("x", "cond"),
            checks=_heads_checks(rotary=False),
            helpers=("MgirAttention", "MgirDiTBlock", "MgirLoopedDiT"),
            helper_sources={"MgirDiTBlock": HELPERS["MgirDiTBlock"], "MgirLoopedDiT": HELPERS["MgirLoopedDiT"]},
            docs_url="https://arxiv.org/abs/2604.09168",
            color=VISION_COLOR,
            inline=["loops", "layers"],
        ),
    ]
