"""Language-model component pack (d09 §9): cross-attention, decoder layers, positions, gated MLPs, Mamba and MoE.

Layers with a ``torch.nn`` class (cross-attention, the decoder layer) lower to it; the others lower to small helper
modules whose sources are in ``component_packs.HELPERS``, copied into the generated file so it stays self-contained.
``MgirAttention`` backs ``core.attn.MultiheadSelfAttention`` when grouped-query heads or rotary positions are on.
Helper sources are platform code; parameters reach them only as type-checked literals. Weight names follow the common
checkpoints (``q_proj``, ``gate_proj``, ``in_proj``) so imports can bind weights by name.
"""

from __future__ import annotations

import math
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
    causal_mask,
    expect_dim,
    expect_floating,
    expect_rank,
    register,
)
from backend.core.engines.model_studio.shapes import ShapeEnv, ShapeError, TensorType, fmt_shape

HELPERS.update(
    {
        "MgirAttention": '''class MgirAttention(nn.Module):
    """Multi-head self-attention over [B, T, E] with grouped-query heads (each of num_kv_heads key/value heads serves
    num_heads / num_kv_heads query heads), an optional causal mask and rotary position embedding (RoPE)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        causal: bool = False,
        rope: bool = False,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = num_heads, num_kv_heads, embed_dim // num_heads
        self.causal, self.rope, self.rope_base, self.dropout = causal, rope, rope_base, dropout
        kv_dim = num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, kv_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, kv_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """RoPE on [B, H, T, d]: the two halves of each head are rotated by position-dependent angles."""
        half = self.head_dim // 2
        freqs = self.rope_base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        angles = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)[:, None] * freqs
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        a, b = x[..., :half], x[..., half:]
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = x.shape
        q = self.q_proj(x).view(batch, steps, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, steps, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, steps, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            q, k = self.rotate(q), self.rotate(k)
        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=self.causal
        )
        return self.out_proj(y.transpose(1, 2).reshape(batch, steps, -1))''',
        "MgirPositionalEmbedding": '''class MgirPositionalEmbedding(nn.Module):
    """Adds a learned embedding of each position 0..T-1 to [B, T, D] (T at most max_len)."""

    def __init__(self, max_len: int, dim: int) -> None:
        super().__init__()
        self.weight = nn.Embedding(max_len, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.weight(torch.arange(x.shape[1], device=x.device))''',
        "MgirSinusoidalPositions": '''class MgirSinusoidalPositions(nn.Module):
    """Adds the fixed sine/cosine position encoding of Vaswani et al. (2017) to [B, T, D]; no parameters."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        self.dim, self.base = dim, base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        position = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[:, None]
        rates = self.base ** (-torch.arange(0, self.dim, 2, device=x.device, dtype=torch.float32) / self.dim)
        table = torch.zeros(x.shape[1], self.dim, device=x.device)
        table[:, 0::2] = torch.sin(position * rates)
        table[:, 1::2] = torch.cos(position * rates[: self.dim // 2])
        return x + table.to(x.dtype)''',
        "MgirGatedMLP": '''class MgirGatedMLP(nn.Module):
    """Gated feed-forward block (Shazeer 2020) over [..., D]: down(act(gate(x)) * up(x)); SwiGLU uses SiLU, GeGLU GELU."""

    def __init__(self, dim: int, hidden: int, activation: str = "swiglu", bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=bias)
        self.up_proj = nn.Linear(dim, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, dim, bias=bias)
        self.act = nn.SiLU() if activation == "swiglu" else nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))''',
        "MgirMamba": '''class MgirMamba(nn.Module):
    """Mamba mixer (Gu and Dao 2023) over [B, T, D]: a gated branch around a causal depthwise Conv1d and a selective
    state-space scan whose step size, B and C depend on the input. Plain PyTorch (a sequential scan, no fused kernel);
    output step t sees only inputs up to t. Put it inside a residual with a norm to make a full block."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dt_rank: int = 0) -> None:
        super().__init__()
        inner = expand * d_model
        self.d_state, self.dt_rank = d_state, dt_rank or -(-d_model // 16)
        self.in_proj = nn.Linear(d_model, 2 * inner, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, d_conv, groups=inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, d_model, bias=False)
        with torch.no_grad():  # step sizes start between 0.001 and 0.1
            low, high = torch.tensor(0.001).log(), torch.tensor(0.1).log()
            dt = torch.exp(torch.rand(inner) * (high - low) + low)
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps = x.shape[1]
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = torch.nn.functional.silu(self.conv1d(u.transpose(1, 2))[..., :steps].transpose(1, 2))
        dt, b, c = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = torch.nn.functional.softplus(self.dt_proj(dt))
        decay = torch.exp(dt.unsqueeze(-1) * -torch.exp(self.A_log))  # [B, T, inner, state]
        drive = dt.unsqueeze(-1) * b.unsqueeze(2) * u.unsqueeze(-1)
        h = u.new_zeros(u.shape[0], u.shape[2], self.d_state)
        ys = []
        for t in range(steps):
            h = decay[:, t] * h + drive[:, t]
            ys.append((h * c[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + u * self.D
        return self.out_proj(y * torch.nn.functional.silu(z))''',
        "MgirMixtureOfExperts": '''class MgirMixtureOfExperts(nn.Module):
    """Sparse mixture of experts over [..., D]: a router sends each token to its top_k of num_experts MLPs and mixes
    their outputs by the renormalised router weights. An expert takes at most capacity_factor * tokens * top_k /
    num_experts tokens (0 = no limit); tokens past that skip it. Also returns the load-balancing loss of Switch
    Transformer, num_experts * sum(share of tokens * mean router probability), which is 1 when the load is even."""

    def __init__(
        self, dim: int, hidden: int, num_experts: int, top_k: int = 2, capacity_factor: float = 1.25
    ) -> None:
        super().__init__()
        self.num_experts, self.top_k, self.capacity_factor = num_experts, top_k, capacity_factor
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)) for _ in range(num_experts)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1, x.shape[-1])
        tokens = flat.shape[0]
        probs = self.router(flat).softmax(dim=-1)
        weights, chosen = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        capacity = tokens
        if self.capacity_factor > 0:
            capacity = int(-(-(self.capacity_factor * tokens * self.top_k) // self.num_experts))
        out = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            rows, slots = (chosen == index).nonzero(as_tuple=True)
            rows, slots = rows[:capacity], slots[:capacity]  # earlier tokens first
            if rows.numel():
                out.index_add_(0, rows, expert(flat[rows]) * weights[rows, slots].unsqueeze(-1))
        load = torch.nn.functional.one_hot(chosen, self.num_experts).to(probs.dtype).sum(1).mean(0) / self.top_k
        aux = self.num_experts * (load * probs.mean(0)).sum()
        return out.reshape(x.shape), aux''',
    }
)

LM_COLOR = "#dc2626"
FFN_ACTIVATIONS = ["relu", "gelu"]
MASK_RANK = 2  # a key padding mask is [B, S]


def _call(*ports: str) -> Callable[[Params, dict[str, str], str], str]:
    def call(p: Params, ins: dict[str, str], ref: str) -> str:
        return f"{ref}({', '.join(ins[name] for name in ports)})"

    return call


def _sequence(x: TensorType, port: str, width: int, name: str, label: str, env: ShapeEnv) -> None:
    expect_floating(x, port, label)
    expect_rank(x, (3,), port, "[B, T, E] (batch first)")
    expect_dim(env, x, -1, width, name, port, label)


def _mha(e: int, kdim: int, bias: bool) -> int:
    """nn.MultiheadAttention parameters: q, k, v and output projections (k and v read kdim features)."""
    return 2 * e * e + 2 * e * kdim + (4 * e if bias else 0)


def _encoder_layer_count(d: int, ff: int) -> int:
    return _mha(d, d, True) + 2 * d * ff + ff + d + 4 * d


# ---- rules --------------------------------------------------------------------------------------------------------


def _cross_attention(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x, context = i["x"], i["context"]
    _sequence(x, "x", p["embed_dim"], "embed_dim", "Cross-attention", env)
    _sequence(context, "context", p["kdim"], "kdim", "Cross-attention", env)
    if env.equal(x.shape[0], context.shape[0], "cross-attention batch") is False:
        raise ShapeError("E-SHAPE-002", f"x is {fmt_shape(x)} but context is {fmt_shape(context)}", port="context")
    mask = i.get("key_padding_mask")
    if mask is not None:
        if mask.dtype != "bool" or mask.rank != MASK_RANK:
            raise ShapeError(
                "E-DTYPE-001",
                f"key_padding_mask must be a bool [B, S] tensor (True marks padding); got {mask.dtype} {fmt_shape(mask)}",
                port="key_padding_mask",
            )
        if env.equal(mask.shape[1], context.shape[1], "padding mask length") is False:
            raise ShapeError(
                "E-SHAPE-002",
                f"key_padding_mask is {fmt_shape(mask)} but context has {fmt_shape(context)}",
                port="key_padding_mask",
            )
    return {"out": x}


def _decoder_layer(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x, memory = i["x"], i.get("memory")
    _sequence(x, "x", p["d_model"], "d_model", "Transformer decoder layer", env)
    if p["cross_attention"] and memory is None:
        raise ShapeError(
            "E-STRUCT-004", "cross_attention is on, so connect the encoder output to memory", port="memory"
        )
    if memory is not None:
        if not p["cross_attention"]:
            raise ShapeError(
                "E-PARAM-002",
                "memory is connected but cross_attention is off; turn it on or remove the edge",
                port="memory",
            )
        _sequence(memory, "memory", p["d_model"], "d_model", "Transformer decoder layer", env)
    return {"out": x}


def _positions(learned: bool) -> Rule:
    label = "Positional embedding" if learned else "Sinusoidal positional encoding"

    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        _sequence(x, "x", p["dim"], "dim", label, env)
        if learned:
            longest = env.upper_bound(x.shape[1])
            if longest is not None and longest > p["max_len"]:
                raise ShapeError(
                    "E-SHAPE-002",
                    f"sequences can be {longest} long but max_len is {p['max_len']}; raise max_len or the symbol's max",
                    port="x",
                )
        return {"out": x}

    return rule


def _last_dim(label: str) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_floating(x, "x", label)
        if x.rank < 1:
            raise ShapeError("E-SHAPE-001", f"{label} needs at least one dimension", port="x")
        expect_dim(env, x, -1, p["dim"], "dim", "x", label)
        return {"out": x}

    return rule


def _mamba(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    _sequence(i["x"], "x", p["d_model"], "d_model", "Mamba block", env)
    return {"out": i["x"]}


def _moe(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    out = _last_dim("Mixture of experts")(env, p, i)["out"]
    return {"out": out, "aux_loss": out.with_shape([], "float32")}


# ---- counts -------------------------------------------------------------------------------------------------------


def _dt_rank(p: Params) -> int:
    return int(p["dt_rank"] or math.ceil(p["d_model"] / 16))


def _mamba_count(p: Params) -> int:
    d, n, d_conv, r = int(p["d_model"]), int(p["d_state"]), int(p["d_conv"]), _dt_rank(p)
    inner = int(p["expand"]) * d
    conv = inner * d_conv + inner
    return d * 2 * inner + conv + inner * (r + 2 * n) + (r * inner + inner) + inner * n + inner + inner * d


def _moe_count(p: Params) -> int:
    d, h, e = int(p["dim"]), int(p["hidden"]), int(p["num_experts"])
    return d * e + e * (d * h + h + h * d + d)


def _decoder_member(p: Params) -> str:
    cls = "TransformerDecoderLayer" if p["cross_attention"] else "TransformerEncoderLayer"
    return (
        f"nn.{cls}({p['d_model']}, {p['nhead']}, dim_feedforward={p['dim_feedforward']}, dropout={p['dropout']!r}, "
        f"activation={p['activation']!r}, batch_first=True, norm_first={p['norm_first']!r})"
    )


def _decoder_call(p: Params, ins: dict[str, str], ref: str) -> str:
    x = ins["x"]
    if p["cross_attention"]:
        mask = f", tgt_mask={causal_mask(x)}, tgt_is_causal=True" if p["causal"] else ""
        return f"{ref}({x}, {ins['memory']}{mask})"
    mask = f", src_mask={causal_mask(x)}, is_causal=True" if p["causal"] else ""
    return f"{ref}({x}{mask})"


def language_components() -> list[Component]:
    return [
        Component(
            id="core.attn.CrossAttention",
            version=1,
            category="attention",
            label="Cross-attention",
            summary="Queries from x [B, T, E] attend to context [B, S, kdim]; optional key padding mask [B, S]",
            inputs=[
                PortSpec("x", rank="[B, T, E]"),
                PortSpec("context", rank="[B, S, kdim]"),
                PortSpec("key_padding_mask", dtype="any", rank="[B, S] bool, True = padding", optional=True),
            ],
            outputs=["out"],
            params=[
                Param("embed_dim", "int", minimum=1, description="Query width E", infer_from="x:-1"),
                Param("kdim", "int", minimum=1, description="Context width", infer_from="context:-1"),
                Param("num_heads", "int", default=8, minimum=1, description="Attention heads"),
                Param("dropout", "float", default=0.0, minimum=0.0, maximum=1.0, description="Attention dropout"),
                Param("bias", "bool", default=True, description="Bias in the projections"),
            ],
            rule=_cross_attention,
            count=lambda p: _mha(p["embed_dim"], p["kdim"], p["bias"]),
            member=lambda p: (
                f"nn.MultiheadAttention({p['embed_dim']}, {p['num_heads']}, dropout={p['dropout']!r}, "
                f"bias={p['bias']!r}, kdim={p['kdim']}, vdim={p['kdim']}, batch_first=True)"
            ),
            call=lambda p, ins, ref: (
                f"{ref}({ins['x']}, {ins['context']}, {ins['context']}, "
                f"key_padding_mask={ins['key_padding_mask']}, need_weights=False)[0]"
            ),
            checks=[
                (
                    lambda p: p["embed_dim"] % p["num_heads"] == 0,
                    "embed_dim must be divisible by num_heads",
                    "num_heads",
                )
            ],
            docs_url="https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html",
            color=LM_COLOR,
            inline=["num_heads"],
        ),
        Component(
            id="core.attn.TransformerDecoderLayer",
            version=1,
            category="attention",
            label="Transformer decoder layer",
            summary="Masked self-attention, optional cross-attention to memory, and a feed-forward block over [B, T, d_model]",
            inputs=[PortSpec("x", rank="[B, T, d_model]"), PortSpec("memory", rank="[B, S, d_model]", optional=True)],
            outputs=["out"],
            params=[
                Param("d_model", "int", minimum=1, description="Model width", infer_from="x:-1"),
                Param("nhead", "int", default=8, minimum=1, description="Attention heads"),
                Param("dim_feedforward", "int", default=2048, minimum=1, description="Feed-forward width"),
                Param("dropout", "float", default=0.1, minimum=0.0, maximum=1.0, description="Dropout"),
                Param("activation", "enum", default="gelu", options=FFN_ACTIVATIONS, description="FFN activation"),
                Param("norm_first", "bool", default=True, description="Pre-norm (True) or post-norm (False)"),
                Param("causal", "bool", default=True, description="Each position sees only itself and earlier ones"),
                Param("cross_attention", "bool", default=False, description="Attend to an encoder's output on memory"),
            ],
            rule=_decoder_layer,
            count=lambda p: (
                _encoder_layer_count(p["d_model"], p["dim_feedforward"])
                + (_mha(p["d_model"], p["d_model"], True) + 2 * p["d_model"] if p["cross_attention"] else 0)
            ),
            member=_decoder_member,
            call=_decoder_call,
            checks=[(lambda p: p["d_model"] % p["nhead"] == 0, "d_model must be divisible by nhead", "nhead")],
            docs_url="https://pytorch.org/docs/stable/generated/torch.nn.TransformerDecoderLayer.html",
            color=LM_COLOR,
            inline=["nhead"],
        ),
        Component(
            id="core.nn.PositionalEmbedding",
            version=1,
            category="embedding",
            label="Positional embedding",
            summary="Adds a learned vector per position to [B, T, D] (GPT-2 style); T at most max_len",
            inputs=[PortSpec("x", rank="[B, T, D]")],
            outputs=["out"],
            params=[
                Param("max_len", "int", minimum=1, description="Longest sequence (block size)", suggested=256),
                Param("dim", "int", minimum=1, description="Vector size D", infer_from="x:-1", suggested=128),
            ],
            rule=_positions(True),
            count=lambda p: p["max_len"] * p["dim"],
            member=lambda p: f"MgirPositionalEmbedding({p['max_len']}, {p['dim']})",
            call=_call("x"),
            helpers=("MgirPositionalEmbedding",),
            color="#db2777",
            inline=["max_len"],
        ),
        Component(
            id="core.nn.SinusoidalPositionalEncoding",
            version=1,
            category="embedding",
            label="Sinusoidal positions",
            summary="Adds the fixed sine/cosine position encoding to [B, T, D]; no parameters, any length",
            inputs=[PortSpec("x", rank="[B, T, D]")],
            outputs=["out"],
            params=[
                Param("dim", "int", minimum=1, description="Vector size D", infer_from="x:-1", suggested=128),
                Param("base", "float", default=10000.0, minimum=1.0, description="Frequency base"),
            ],
            rule=_positions(False),
            member=lambda p: f"MgirSinusoidalPositions({p['dim']}, {p['base']!r})",
            call=_call("x"),
            helpers=("MgirSinusoidalPositions",),
            color="#db2777",
        ),
        Component(
            id="core.nn.GatedMLP",
            version=1,
            category="mlp",
            label="Gated MLP",
            summary="SwiGLU / GeGLU feed-forward over [..., D]: down(act(gate(x)) * up(x))",
            inputs=[PortSpec("x", rank="[..., D]")],
            outputs=["out"],
            params=[
                Param("dim", "int", minimum=1, description="Input and output width D", infer_from="x:-1"),
                Param("hidden", "int", minimum=1, description="Hidden width", suggested=256),
                Param("activation", "enum", default="swiglu", options=["swiglu", "geglu"], description="Gate type"),
                Param("bias", "bool", default=False, description="Bias in the projections"),
            ],
            rule=_last_dim("Gated MLP"),
            count=lambda p: 3 * p["dim"] * p["hidden"] + ((2 * p["hidden"] + p["dim"]) if p["bias"] else 0),
            member=lambda p: (
                f"MgirGatedMLP({p['dim']}, {p['hidden']}, activation={p['activation']!r}, bias={p['bias']!r})"
            ),
            call=_call("x"),
            helpers=("MgirGatedMLP",),
            color="#2563eb",
            inline=["hidden"],
        ),
        Component(
            id="pack.ssm.MambaBlock",
            version=1,
            category="ssm",
            label="Mamba block",
            summary="Selective state-space mixer over [B, T, D] (causal, plain PyTorch); add a norm and a residual",
            inputs=[PortSpec("x", rank="[B, T, D]")],
            outputs=["out"],
            params=[
                Param("d_model", "int", minimum=1, description="Model width D", infer_from="x:-1"),
                Param("d_state", "int", default=16, minimum=1, description="State size per channel"),
                Param("d_conv", "int", default=4, minimum=1, description="Causal convolution width"),
                Param("expand", "int", default=2, minimum=1, description="Inner width = expand * D"),
                Param("dt_rank", "int", default=0, minimum=0, description="Step-size rank (0 = ceil(D / 16))"),
            ],
            rule=_mamba,
            count=_mamba_count,
            member=lambda p: (
                f"MgirMamba({p['d_model']}, d_state={p['d_state']}, d_conv={p['d_conv']}, expand={p['expand']}, "
                f"dt_rank={_dt_rank(p)})"
            ),
            call=_call("x"),
            helpers=("MgirMamba",),
            color="#7c3aed",
            inline=["d_state"],
        ),
        Component(
            id="pack.moe.MixtureOfExperts",
            version=1,
            category="mlp",
            label="Mixture of experts",
            summary="Top-k routed MLP experts over [..., D]; second output is the load-balancing loss (add it to the loss)",
            inputs=[PortSpec("x", rank="[..., D]")],
            outputs=["out", "aux_loss"],
            params=[
                Param("dim", "int", minimum=1, description="Input and output width D", infer_from="x:-1"),
                Param("hidden", "int", minimum=1, description="Hidden width of each expert", suggested=256),
                Param("num_experts", "int", default=4, minimum=2, description="Experts N"),
                Param("top_k", "int", default=2, minimum=1, description="Experts per token"),
                Param(
                    "capacity_factor",
                    "float",
                    default=1.25,
                    minimum=0.0,
                    description="Expert capacity as a multiple of an even share (0 = no limit)",
                ),
            ],
            rule=_moe,
            count=_moe_count,
            member=lambda p: (
                f"MgirMixtureOfExperts({p['dim']}, {p['hidden']}, {p['num_experts']}, top_k={p['top_k']}, "
                f"capacity_factor={p['capacity_factor']!r})"
            ),
            call=_call("x"),
            checks=[(lambda p: p["top_k"] <= p["num_experts"], "top_k cannot be larger than num_experts", "top_k")],
            helpers=("MgirMixtureOfExperts",),
            color="#2563eb",
            inline=["num_experts", "top_k"],
        ),
    ]


if "core.attn.CrossAttention@1" not in COMPONENTS:
    register(language_components(), [{"id": "ssm", "label": "State space", "icon": "wave"}])
