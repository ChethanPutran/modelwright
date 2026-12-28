"""Recent architecture components: the looped Transformer, latent and differential attention, and diffusion Transformers.

Written here rather than taken from ``torch.nn``: each lowers to helper modules in ``component_packs.HELPERS`` (some
build on ``MgirAttention`` and ``MgirGatedMLP`` of the language pack), copied into the generated file. Sources:

- looped Transformer: weights shared across depth with input injection (Yang et al. 2023, arXiv 2311.12424; the
  Universal Transformer, Dehghani et al. 2018);
- latent attention: keys and values rebuilt from a small shared latent (DeepSeek-V2, arXiv 2405.04434), with the
  rotary embedding on whole heads instead of the paper's separate rotary part;
- differential attention: the difference of two softmax maps (Ye et al. 2024, arXiv 2410.05258);
- DiT block: adaLN-Zero conditioning (Peebles and Xie 2022, arXiv 2212.09748).
"""

from __future__ import annotations

from collections.abc import Callable

import sympy as sp

from backend.core.engines.model_studio.component_packs import HELPERS
from backend.core.engines.model_studio.component_packs_language import _call, _mha, _sequence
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

HELPERS.update(
    {
        "MgirLoopedTransformer": '''class MgirLoopedTransformer(nn.Module):
    """Looped Transformer over [B, T, D]: one stack of pre-norm causal blocks applied ``loops`` times with the same
    weights. With input injection each pass starts from state + input, so the prompt stays in view at every loop.
    More loops add computation, not parameters."""

    def __init__(
        self, d_model: int, num_heads: int, hidden: int, layers: int = 1, loops: int = 4,
        input_injection: bool = True, causal: bool = True,
    ) -> None:
        super().__init__()
        self.loops, self.input_injection = loops, input_injection
        self.attn_norms = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(layers))
        self.attns = nn.ModuleList(
            MgirAttention(d_model, num_heads, num_heads, causal=causal, rope=True, bias=False) for _ in range(layers)
        )
        self.mlp_norms = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(layers))
        self.mlps = nn.ModuleList(MgirGatedMLP(d_model, hidden) for _ in range(layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = torch.zeros_like(x) if self.input_injection else x
        for _ in range(self.loops):
            if self.input_injection:
                state = state + x
            for attn_norm, attn, mlp_norm, mlp in zip(self.attn_norms, self.attns, self.mlp_norms, self.mlps):
                state = state + attn(attn_norm(state))
                state = state + mlp(mlp_norm(state))
        return state''',
        "MgirLatentAttention": '''class MgirLatentAttention(nn.Module):
    """Multi-head latent attention over [B, T, D]: keys and values are rebuilt from one latent of width kv_rank, so a
    cache would hold kv_rank numbers per token instead of 2 * D. Rotary positions act on whole heads."""

    def __init__(self, d_model: int, num_heads: int, kv_rank: int, causal: bool = True) -> None:
        super().__init__()
        self.num_heads, self.head_dim, self.causal = num_heads, d_model // num_heads, causal
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, kv_rank, bias=False)
        self.kv_norm = nn.RMSNorm(kv_rank)
        self.k_up = nn.Linear(kv_rank, d_model, bias=False)
        self.v_up = nn.Linear(kv_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        half = self.head_dim // 2
        freqs = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        angles = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)[:, None] * freqs
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        a, b = x[..., :half], x[..., half:]
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, width = x.shape
        latent = self.kv_norm(self.kv_down(x))
        q, k, v = (
            y.view(batch, steps, self.num_heads, self.head_dim).transpose(1, 2)
            for y in (self.q_proj(x), self.k_up(latent), self.v_up(latent))
        )
        y = nn.functional.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v, is_causal=self.causal)
        return self.out_proj(y.transpose(1, 2).reshape(batch, steps, width))''',
        "MgirDifferentialAttention": '''class MgirDifferentialAttention(nn.Module):
    """Differential attention over [B, T, D]: each head subtracts a second softmax map, scaled by a learned lambda,
    from its first, which cancels attention both maps put on irrelevant tokens."""

    def __init__(self, d_model: int, num_heads: int, lambda_init: float = 0.8, causal: bool = True) -> None:
        super().__init__()
        self.num_heads, self.head_dim, self.causal = num_heads, d_model // num_heads, causal
        self.lambda_init = lambda_init
        self.q_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.k_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.lambda_q1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.head_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, width = x.shape
        q = self.q_proj(x).view(batch, steps, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k = self.k_proj(x).view(batch, steps, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        v = self.v_proj(x).view(batch, steps, self.num_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / self.head_dim**0.5
        if self.causal:
            hidden = torch.ones(steps, steps, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(hidden, float("-inf"))
        first, second = scores.softmax(dim=-1)
        weight = (
            torch.exp((self.lambda_q1 * self.lambda_k1).sum())
            - torch.exp((self.lambda_q2 * self.lambda_k2).sum())
            + self.lambda_init
        )
        y = self.head_norm((first - weight * second) @ v) * (1 - self.lambda_init)
        return self.out_proj(y.transpose(1, 2).reshape(batch, steps, width))''',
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
        "MgirUnpatchify": '''class MgirUnpatchify(nn.Module):
    """Image from patch tokens: a linear map of [B, N, D] to pixels, laid out as [B, C, S, S]. The map starts at zero,
    as the output layer of a diffusion Transformer does."""

    def __init__(self, dim: int, channels: int, patch_size: int, image_size: int) -> None:
        super().__init__()
        self.patch_size, self.image_size = patch_size, image_size
        self.proj = nn.Linear(dim, channels * patch_size * patch_size)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pixels = self.proj(x).transpose(1, 2)
        return nn.functional.fold(pixels, self.image_size, self.patch_size, stride=self.patch_size)''',
        "MgirUnpatchifyClip": '''class MgirUnpatchifyClip(nn.Module):
    """Clip from cube tokens: a linear map of [B, N, D] to pixels, laid out as [B, C, T, S, S]. The cubes are in the
    order a flattened Conv3d gives: row by row, moment after moment. The map starts at zero, as in a diffusion
    Transformer."""

    def __init__(self, dim: int, channels: int, patch_size: int, patch_frames: int, image_size: int, frames: int) -> None:
        super().__init__()
        side = image_size // patch_size
        self.cubes = (frames // patch_frames, side, side, channels, patch_frames, patch_size, patch_size)
        self.shape = (channels, frames, image_size, image_size)
        self.proj = nn.Linear(dim, channels * patch_frames * patch_size * patch_size)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cubes = self.proj(x).reshape(x.shape[0], *self.cubes)
        return cubes.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(x.shape[0], *self.shape)''',
    }
)

LM_COLOR, VISION_COLOR = "#dc2626", "#7c3aed"
Check = Callable[[Params], bool]
MODULATIONS = 6  # shift, scale and gate of the two branches of a DiT block


def _tokens(label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        _sequence(i["x"], "x", p["d_model"], "d_model", label, env)
        return {"out": i["x"]}

    return rule


def _dit(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x, cond = i["x"], i["cond"]
    _sequence(x, "x", p["d_model"], "d_model", "DiT block", env)
    expect_floating(cond, "cond", "DiT block")
    expect_rank(cond, (2,), "cond", "[B, D]")
    expect_dim(env, cond, -1, p["d_model"], "d_model", "cond", "DiT block")
    if env.equal(x.shape[0], cond.shape[0], "DiT batch") is False:
        raise ShapeError("E-SHAPE-002", f"x is {fmt_shape(x)} but cond is {fmt_shape(cond)}", port="cond")
    return {"out": x}


def _unpatchify(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    _sequence(x, "x", p["dim"], "dim", "Unpatchify", env)
    side = p["image_size"]
    patches = (side // p["patch_size"]) ** 2
    if env.equal(x.shape[1], sp.Integer(patches), "patch count") is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"a {side} x {side} image has {patches} patches of {p['patch_size']}, but x is {fmt_shape(x)}",
            port="x",
        )
    return {"out": x.with_shape([x.shape[0], sp.Integer(p["channels"]), sp.Integer(side), sp.Integer(side)])}


def _unpatchify_clip(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    _sequence(x, "x", p["dim"], "dim", "Unpatchify clip", env)
    side, frames = p["image_size"], p["frames"]
    cubes = (side // p["patch_size"]) ** 2 * (frames // p["patch_frames"])
    if env.equal(x.shape[1], sp.Integer(cubes), "cube count") is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"{frames} frames of {side} x {side} have {cubes} cubes of {p['patch_frames']} x {p['patch_size']} x "
            f"{p['patch_size']}, but x is {fmt_shape(x)}",
            port="x",
        )
    return {"out": x.with_shape([x.shape[0], *(sp.Integer(v) for v in (p["channels"], frames, side, side))])}


def _loop_count(p: Params) -> int:
    d, h = int(p["d_model"]), int(p["hidden"])
    return int(p["layers"]) * (4 * d * d + 3 * d * h + 2 * d)


def _latent_count(p: Params) -> int:
    d, r = int(p["d_model"]), int(p["kv_rank"])
    return 2 * d * d + 3 * d * r + r


def _differential_count(p: Params) -> int:
    d = int(p["d_model"])
    return 6 * d * d + 5 * (d // int(p["num_heads"]))


def _dit_count(p: Params) -> int:
    d, h = int(p["d_model"]), int(p["hidden"])
    return _mha(d, d, True) + 2 * d * h + h + d + MODULATIONS * d * d + MODULATIONS * d


def _looped_dit_count(p: Params) -> int:
    return int(p["layers"]) * _dit_count(p) + int(p["loops"]) * int(p["d_model"])


def _heads_checks(rotary: bool) -> list[tuple[Check, str, str]]:
    checks: list[tuple[Check, str, str]] = [
        (lambda p: p["d_model"] % p["num_heads"] == 0, "d_model must be divisible by num_heads", "num_heads")
    ]
    if rotary:
        checks.append(
            (
                lambda p: (p["d_model"] // p["num_heads"]) % 2 == 0,
                "rotary positions need an even head width (d_model / num_heads)",
                "num_heads",
            )
        )
    return checks


def _width() -> Param:
    return Param("d_model", "int", minimum=1, description="Model width D", infer_from="x:-1")


def _heads(default: int = 4) -> Param:
    return Param("num_heads", "int", default=default, minimum=1, description="Attention heads")


def _causal() -> Param:
    return Param("causal", "bool", default=True, description="Each position sees only itself and earlier ones")


def modern_components() -> list[Component]:
    return [
        Component(
            id="pack.loop.LoopedTransformer",
            version=1,
            category="attention",
            label="Looped Transformer",
            summary="Pre-norm Transformer blocks applied several times with the same weights over [B, T, D]",
            inputs=[PortSpec("x", rank="[B, T, D]")],
            outputs=["out"],
            params=[
                _width(),
                _heads(),
                Param("hidden", "int", minimum=1, description="SwiGLU feed-forward width", suggested=344),
                Param("layers", "int", default=1, minimum=1, maximum=64, description="Blocks in one loop"),
                Param("loops", "int", default=4, minimum=1, maximum=64, description="Passes through the blocks"),
                Param("input_injection", "bool", default=True, description="Add the input again before every pass"),
                _causal(),
            ],
            rule=_tokens("Looped Transformer"),
            count=_loop_count,
            member=lambda p: (
                f"MgirLoopedTransformer({p['d_model']}, {p['num_heads']}, {p['hidden']}, layers={p['layers']}, "
                f"loops={p['loops']}, input_injection={p['input_injection']!r}, causal={p['causal']!r})"
            ),
            call=_call("x"),
            checks=_heads_checks(rotary=True),
            helpers=("MgirAttention", "MgirGatedMLP", "MgirLoopedTransformer"),
            docs_url="https://arxiv.org/abs/2311.12424",
            color=LM_COLOR,
            inline=["loops", "layers"],
        ),
        Component(
            id="pack.attn.LatentAttention",
            version=1,
            category="attention",
            label="Latent attention (MLA)",
            summary="Self-attention whose keys and values come from a small shared latent (DeepSeek-V2 style), with RoPE",
            inputs=[PortSpec("x", rank="[B, T, D]")],
            outputs=["out"],
            params=[
                _width(),
                _heads(),
                Param("kv_rank", "int", minimum=1, description="Width of the key/value latent", suggested=32),
                _causal(),
            ],
            rule=_tokens("Latent attention"),
            count=_latent_count,
            member=lambda p: (
                f"MgirLatentAttention({p['d_model']}, {p['num_heads']}, {p['kv_rank']}, causal={p['causal']!r})"
            ),
            call=_call("x"),
            checks=_heads_checks(rotary=True),
            helpers=("MgirLatentAttention",),
            docs_url="https://arxiv.org/abs/2405.04434",
            color=LM_COLOR,
            inline=["num_heads", "kv_rank"],
        ),
        Component(
            id="pack.attn.DifferentialAttention",
            version=1,
            category="attention",
            label="Differential attention",
            summary="Self-attention that subtracts a second attention map to cancel noise; no position encoding of its own",
            inputs=[PortSpec("x", rank="[B, T, D]")],
            outputs=["out"],
            params=[
                _width(),
                _heads(),
                Param(
                    "lambda_init",
                    "float",
                    default=0.8,
                    minimum=0.0,
                    maximum=0.99,
                    description="Starting weight of the second map",
                ),
                _causal(),
            ],
            rule=_tokens("Differential attention"),
            count=_differential_count,
            member=lambda p: (
                f"MgirDifferentialAttention({p['d_model']}, {p['num_heads']}, lambda_init={p['lambda_init']!r}, "
                f"causal={p['causal']!r})"
            ),
            call=_call("x"),
            checks=_heads_checks(rotary=False),
            helpers=("MgirDifferentialAttention",),
            docs_url="https://arxiv.org/abs/2410.05258",
            color=LM_COLOR,
            inline=["num_heads"],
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
            docs_url="https://arxiv.org/abs/2604.09168",
            color=VISION_COLOR,
            inline=["loops", "layers"],
        ),
        Component(
            id="pack.vision.Unpatchify",
            version=1,
            category="vision",
            label="Unpatchify",
            summary="Patch tokens [B, N, D] back to a square image [B, C, S, S] through a linear layer",
            inputs=[PortSpec("x", rank="[B, N, D]")],
            outputs=["out"],
            params=[
                Param("dim", "int", minimum=1, description="Token width D", infer_from="x:-1"),
                Param("channels", "int", default=3, minimum=1, description="Image channels C"),
                Param("patch_size", "int", default=4, minimum=1, description="Patch side"),
                Param("image_size", "int", default=32, minimum=1, description="Image side S"),
            ],
            rule=_unpatchify,
            count=lambda p: (p["dim"] + 1) * p["channels"] * p["patch_size"] ** 2,
            member=lambda p: f"MgirUnpatchify({p['dim']}, {p['channels']}, {p['patch_size']}, {p['image_size']})",
            call=_call("x"),
            checks=[
                (
                    lambda p: p["image_size"] % p["patch_size"] == 0,
                    "image_size must be divisible by patch_size",
                    "patch_size",
                )
            ],
            helpers=("MgirUnpatchify",),
            color=VISION_COLOR,
            inline=["patch_size"],
        ),
        Component(
            id="pack.vision.UnpatchifyClip",
            version=1,
            category="vision",
            label="Unpatchify clip",
            summary="Cube tokens [B, N, D] back to a clip [B, C, T, S, S] through a linear layer",
            inputs=[PortSpec("x", rank="[B, N, D]")],
            outputs=["out"],
            params=[
                Param("dim", "int", minimum=1, description="Token width D", infer_from="x:-1"),
                Param("channels", "int", default=3, minimum=1, description="Clip channels C"),
                Param("patch_size", "int", default=4, minimum=1, description="Cube side in pixels"),
                Param("patch_frames", "int", default=2, minimum=1, description="Frames in a cube"),
                Param("image_size", "int", default=32, minimum=1, description="Frame side S"),
                Param("frames", "int", default=8, minimum=1, description="Frames T"),
            ],
            rule=_unpatchify_clip,
            count=lambda p: (p["dim"] + 1) * p["channels"] * p["patch_frames"] * p["patch_size"] ** 2,
            member=lambda p: (
                f"MgirUnpatchifyClip({p['dim']}, {p['channels']}, {p['patch_size']}, {p['patch_frames']}, "
                f"{p['image_size']}, {p['frames']})"
            ),
            call=_call("x"),
            checks=[
                (
                    lambda p: p["image_size"] % p["patch_size"] == 0,
                    "image_size must be divisible by patch_size",
                    "patch_size",
                ),
                (
                    lambda p: p["frames"] % p["patch_frames"] == 0,
                    "frames must be divisible by patch_frames",
                    "patch_frames",
                ),
            ],
            helpers=("MgirUnpatchifyClip",),
            color=VISION_COLOR,
            inline=["patch_size", "patch_frames"],
        ),
    ]


if "pack.loop.LoopedTransformer@1" not in COMPONENTS:
    register(modern_components(), [])
