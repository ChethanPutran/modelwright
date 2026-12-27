"""Component packs beyond torch.nn (d09 §9): state-space, temporal convolution, diffusion, VAE, graph neural network,
vision transformer layers and metrics.

These layers have no single ``torch.nn`` class, so each pack component lowers to a small helper module whose source is
in ``HELPERS``. Code generation copies the helpers a graph uses into the generated file, which stays self-contained
(the model server, project export and dry-run all run that one file). Helper sources are platform code, never user
input; parameters reach them only as type-checked literals.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from backend.core.engines.model_studio.components import (
    COMPONENTS,
    Component,
    Inputs,
    Param,
    Params,
    PortSpec,
    conv_out,
    expect_dim,
    expect_floating,
    expect_rank,
    register,
)
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL, ShapeEnv, ShapeError, TensorType, fmt_shape

TIE_HELPER = "mgir_tie_weights"  # added to a generated file when a node shares another node's weight

HELPERS: dict[str, str] = {
    TIE_HELPER: '''def mgir_tie_weights(module: nn.Module, ties: dict[str, str]) -> None:
    """Share weights (``{"head.weight": "embed.weight"}``) and keep one copy of each in state dicts.

    The tied name is left out of ``state_dict()`` while it still shares the source's tensor, and loading fills it back
    from the source, so weight files hold every tensor once and load into the model as built."""
    for name, source in ties.items():
        owner, attr = name.rsplit(".", 1)
        src_owner, src_attr = source.rsplit(".", 1)
        setattr(module.get_submodule(owner), attr, getattr(module.get_submodule(src_owner), src_attr))

    def drop(mod: nn.Module, state: dict, prefix: str, local_metadata: dict) -> None:
        for name, source in ties.items():
            tied, src = state.get(prefix + name), state.get(prefix + source)
            if tied is not None and src is not None and tied.data_ptr() == src.data_ptr():
                del state[prefix + name]

    def fill(mod: nn.Module, state: dict, prefix: str, *args: object) -> None:
        for name, source in ties.items():
            owner, attr = name.rsplit(".", 1)
            shared = isinstance(getattr(mod.get_submodule(owner), attr, None), nn.Parameter)
            if shared and prefix + name not in state and prefix + source in state:
                state[prefix + name] = state[prefix + source]

    module.register_state_dict_post_hook(drop)
    module.register_load_state_dict_pre_hook(fill)''',
    "MgirDiagonalSSM": '''class MgirDiagonalSSM(nn.Module):
    """Diagonal state-space layer (S4D-style) over [B, T, D], computed as a causal convolution with an FFT."""

    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.log_dt = nn.Parameter(torch.linspace(-6.9, -2.3, d_model))  # step sizes from 0.001 to 0.1
        self.log_a = nn.Parameter(torch.full((d_model, d_state), -0.69))  # decay rates exp(log_a) = 0.5
        self.b = nn.Parameter(torch.randn(d_model, d_state) / d_state**0.5)
        self.c = nn.Parameter(torch.randn(d_model, d_state) / d_state**0.5)
        self.d = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps = x.shape[1]
        dt = self.log_dt.exp().unsqueeze(-1)
        a = -self.log_a.exp() * dt
        t = torch.arange(steps, device=x.device, dtype=x.dtype)
        kernel = torch.einsum("dn,dnt->dt", self.c * self.b * dt, torch.exp(a.unsqueeze(-1) * t))
        n = 2 * steps
        y = torch.fft.irfft(torch.fft.rfft(x.transpose(1, 2), n=n) * torch.fft.rfft(kernel, n=n), n=n)[..., :steps]
        return y.transpose(1, 2) + x * self.d''',
    "MgirTCNBlock": '''class MgirTCNBlock(nn.Module):
    """Temporal convolution block (Bai et al. 2018) over [B, C, L]: two dilated causal Conv1d, each with ReLU and dropout,
    plus a residual (a 1x1 Conv1d when the channel count changes). Output step t sees only inputs up to t."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation  # left padding only, so no step sees the future
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dropout(torch.relu(self.conv1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.dropout(torch.relu(self.conv2(nn.functional.pad(y, (self.pad, 0)))))
        return torch.relu(y + self.residual(x))''',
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
    "MgirGraphConv": '''class MgirGraphConv(nn.Module):
    """Graph convolution (Kipf and Welling) on dense adjacency: x [B, N, F], adj [B, N, N] -> [B, N, out]."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a = adj.to(x.dtype) + torch.eye(adj.shape[-1], device=adj.device, dtype=x.dtype)
        scale = a.sum(-1).clamp(min=1e-6).pow(-0.5)
        return (scale.unsqueeze(-1) * a * scale.unsqueeze(-2)) @ self.linear(x)''',
    "MgirPatchEmbedding": '''class MgirPatchEmbedding(nn.Module):
    """Vision transformer patch embedding: non-overlapping p x p patches of [B, C, H, W] projected to [B, N, D]."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)''',
    "MgirClassTokenPosition": '''class MgirClassTokenPosition(nn.Module):
    """Prepends a learned class (CLS) token to [B, N, D] and adds learned position embeddings: [B, N + 1, D]."""

    def __init__(self, dim: int, tokens: int) -> None:
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.positions = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)
        return x + self.positions''',
}


def _call(*ports: str) -> Any:
    def call(p: Params, ins: dict[str, str], ref: str) -> str:
        return f"{ref}({', '.join(ins[name] for name in ports)})"

    return call


def _same_shape(env: ShapeEnv, a: TensorType, b: TensorType, label: str, port: str) -> None:
    if a.rank != b.rank or any(
        env.equal(x, y, f"{label} shape") is False for x, y in zip(a.shape, b.shape, strict=True)
    ):
        raise ShapeError(
            "E-SHAPE-002", f"{label} needs inputs of the same shape; got {fmt_shape(a)} and {fmt_shape(b)}", port=port
        )


# ---- rules --------------------------------------------------------------------------------------------------------


def _ssm(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_rank(x, (3,), "x", "[B, T, D]")
    expect_floating(x, "x", "State-space layer")
    expect_dim(env, x, -1, p["d_model"], "d_model", "x", "State-space layer")
    return {"out": x}


def _tcn_block(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_rank(x, (3,), "x", "[B, C, L]")
    expect_floating(x, "x", "TCN block")
    expect_dim(env, x, 1, p["in_channels"], "in_channels", "x", "TCN block")
    return {"out": x.with_shape([x.shape[0], sp.Integer(p["out_channels"]), x.shape[2]])}


def _tcn_count(p: Params) -> int:
    cin, cout, k = int(p["in_channels"]), int(p["out_channels"]), int(p["kernel_size"])
    residual = cin * cout + cout if cin != cout else 0
    return cout * cin * k + cout + cout * cout * k + cout + residual


def _tcn_member(p: Params) -> str:
    return (
        f"MgirTCNBlock({p['in_channels']}, {p['out_channels']}, kernel_size={p['kernel_size']}, "
        f"dilation={p['dilation']}, dropout={float(p['dropout'])!r})"
    )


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


def _graph_conv(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x, adj = i["x"], i["adj"]
    expect_rank(x, (3,), "x", "[B, N, F]")
    expect_rank(adj, (3,), "adj", "[B, N, N]")
    expect_floating(x, "x", "Graph convolution")
    expect_dim(env, x, -1, p["in_features"], "in_features", "x", "Graph convolution")
    nodes_ok = env.equal(adj.shape[1], adj.shape[2], "adjacency is square") is not False
    if not nodes_ok or env.equal(adj.shape[1], x.shape[1], "graph nodes") is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"adj must be [B, N, N] for x {fmt_shape(x)}; got {fmt_shape(adj)}",
            port="adj",
        )
    return {"out": x.with_shape([*x.shape[:-1], sp.Integer(p["out_features"])])}


def _patch_embedding(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_rank(x, (4,), "x", "[B, C, H, W]")
    expect_floating(x, "x", "Patch embedding")
    expect_dim(env, x, 1, p["in_channels"], "in_channels", "x", "Patch embedding")
    size = p["patch_size"]
    rows, cols = (conv_out(x.shape[a], size, size, 0, 1) for a in (2, 3))
    return {"out": x.with_shape([x.shape[0], rows * cols, sp.Integer(p["embed_dim"])])}


def _class_token_position(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_rank(x, (3,), "x", "[B, N, D]")
    expect_floating(x, "x", "Class token and positions")
    expect_dim(env, x, -1, p["dim"], "dim", "x", "Class token and positions")
    tokens = x.shape[1] + 1
    if env.equal(tokens, sp.Integer(p["tokens"]), "class token positions") is False:
        raise ShapeError(
            "E-SHAPE-002",
            f"tokens must be N + 1 = {tokens} for input {fmt_shape(x)} (the class token plus each patch); "
            f"got {p['tokens']}",
            port="x",
        )
    return {"out": x.with_shape([x.shape[0], tokens, x.shape[2]])}


def _accuracy(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    pred, target = i["pred"], i["target"]
    expect_rank(pred, (2,), "pred", "[N, classes]")
    if target.dtype not in INTEGRAL:
        raise ShapeError(
            "E-DTYPE-001", f"Accuracy needs class indices (int64) on target, got {target.dtype}", port="target"
        )
    expect_rank(target, (1,), "target", "[N]")
    if env.equal(pred.shape[0], target.shape[0], "accuracy batch") is False:
        raise ShapeError(
            "E-SHAPE-002", f"pred {fmt_shape(pred)} and target {fmt_shape(target)} differ in N", port="target"
        )
    return {"out": pred.with_shape([], "float32")}


def _mae(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    pred, target = i["pred"], i["target"]
    expect_floating(pred, "pred", "Mean absolute error")
    expect_floating(target, "target", "Mean absolute error")
    _same_shape(env, pred, target, "Mean absolute error", "target")
    return {"out": pred.with_shape([])}


# ---- components ---------------------------------------------------------------------------------------------------

PACK_CATEGORIES = [
    {"id": "ssm", "label": "State space", "icon": "wave"},
    {"id": "generative", "label": "Generative (diffusion, VAE)", "icon": "generators"},
    {"id": "graph", "label": "Graph neural networks", "icon": "graphNet"},
    {"id": "metric", "label": "Metrics (objective outputs)", "icon": "gauge"},
    {"id": "vision", "label": "Vision transformer", "icon": "imageFrame"},
]


def pack_components() -> list[Component]:
    return [
        Component(
            id="pack.ssm.DiagonalSSM",
            version=1,
            category="ssm",
            label="State-space layer",
            summary="Diagonal linear state-space model (S4D-style) mixing along T of [B, T, D], with a skip term",
            inputs=[PortSpec("x", rank="[B, T, D]")],
            outputs=["out"],
            params=[
                Param("d_model", "int", minimum=1, description="Channels D", infer_from="x:-1"),
                Param("d_state", "int", default=16, minimum=1, maximum=1024, description="State size per channel"),
            ],
            rule=_ssm,
            count=lambda p: 3 * p["d_model"] * p["d_state"] + 2 * p["d_model"],
            member=lambda p: f"MgirDiagonalSSM({p['d_model']}, {p['d_state']})",
            call=_call("x"),
            helpers=("MgirDiagonalSSM",),
            color="#0891b2",
            inline=["d_state"],
        ),
        Component(
            id="pack.temporal.TCNBlock",
            version=1,
            category="cnn",
            label="TCN block",
            summary="Temporal convolution block over [B, C, L]: two dilated causal Conv1d with a residual; "
            "stack blocks with dilations 1, 2, 4, ... to see far back",
            inputs=[PortSpec("x", rank="[B, C, L]")],
            outputs=["out"],
            params=[
                Param("in_channels", "int", minimum=1, description="Input channels C", infer_from="x:1"),
                Param("out_channels", "int", minimum=1, description="Output channels", suggested=32),
                Param("kernel_size", "int", default=3, minimum=1, maximum=64, description="Kernel size"),
                Param("dilation", "int", default=1, minimum=1, maximum=4096, description="Gap between kernel taps"),
                Param("dropout", "float", default=0.0, minimum=0.0, maximum=1.0, description="Dropout after each conv"),
            ],
            rule=_tcn_block,
            count=_tcn_count,
            member=_tcn_member,
            call=_call("x"),
            helpers=("MgirTCNBlock",),
            docs_url="https://arxiv.org/abs/1803.01271",
            color="#7c3aed",
            inline=["out_channels", "dilation"],
        ),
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
            id="pack.gnn.GraphConv",
            version=1,
            category="graph",
            label="Graph convolution",
            summary="GCN layer on a dense adjacency matrix: x [B, N, F], adj [B, N, N] to [B, N, out]",
            inputs=[PortSpec("x", rank="[B, N, F]"), PortSpec("adj", dtype="any", rank="[B, N, N]")],
            outputs=["out"],
            params=[
                Param("in_features", "int", minimum=1, description="Node features F", infer_from="x:-1"),
                Param("out_features", "int", minimum=1, description="Output features"),
                Param("bias", "bool", default=True, description="Learn an additive bias"),
            ],
            rule=_graph_conv,
            count=lambda p: p["in_features"] * p["out_features"] + (p["out_features"] if p["bias"] else 0),
            member=lambda p: (
                f"MgirGraphConv({p['in_features']}, {p['out_features']}{'' if p['bias'] else ', bias=False'})"
            ),
            call=_call("x", "adj"),
            helpers=("MgirGraphConv",),
            color="#16a34a",
            inline=["out_features"],
        ),
        Component(
            id="pack.metric.Accuracy",
            version=1,
            category="metric",
            label="Accuracy",
            summary="Share of rows whose largest logit is the target class; an extra objective output is logged",
            inputs=[PortSpec("pred", rank="[N, C]"), PortSpec("target", dtype="integral", rank="[N]")],
            outputs=["out"],
            params=[],
            rule=_accuracy,
            call=lambda p, ins, ref: f"({ins['pred']}.argmax(dim=-1) == {ins['target']}).float().mean()",
            color="#475569",
        ),
        Component(
            id="pack.metric.MeanAbsoluteError",
            version=1,
            category="metric",
            label="Mean absolute error",
            summary="Mean of |pred - target|; an extra objective output is logged",
            inputs=[PortSpec("pred"), PortSpec("target")],
            outputs=["out"],
            params=[],
            rule=_mae,
            call=lambda p, ins, ref: f"({ins['pred']} - {ins['target']}).abs().mean()",
            color="#475569",
        ),
        Component(
            id="pack.vision.PatchEmbedding",
            version=1,
            category="vision",
            label="Patch embedding",
            summary="Cuts [B, C, H, W] into non-overlapping p x p patches and projects each to D: [B, N, D]",
            inputs=[PortSpec("x", rank="[B, C, H, W]")],
            outputs=["out"],
            params=[
                Param("in_channels", "int", minimum=1, description="Image channels C", infer_from="x:1", suggested=3),
                Param("embed_dim", "int", minimum=1, description="Embedding width D", suggested=768),
                Param("patch_size", "int", default=16, minimum=1, description="Patch side p in pixels"),
            ],
            rule=_patch_embedding,
            count=lambda p: p["in_channels"] * p["patch_size"] ** 2 * p["embed_dim"] + p["embed_dim"],
            member=lambda p: f"MgirPatchEmbedding({p['in_channels']}, {p['embed_dim']}, {p['patch_size']})",
            call=_call("x"),
            helpers=("MgirPatchEmbedding",),
            color="#007AFF",
            inline=["patch_size", "embed_dim"],
        ),
        Component(
            id="pack.vision.ClassTokenPosition",
            version=1,
            category="vision",
            label="Class token and positions",
            summary="Prepends a learned CLS token to [B, N, D] and adds learned position embeddings: [B, N + 1, D]",
            inputs=[PortSpec("x", rank="[B, N, D]")],
            outputs=["out"],
            params=[
                Param("dim", "int", minimum=1, description="Token width D", infer_from="x:-1", suggested=768),
                Param(
                    "tokens",
                    "int",
                    minimum=2,
                    description="Positions N + 1 (the CLS token plus each patch)",
                    suggested=197,
                ),
            ],
            rule=_class_token_position,
            count=lambda p: p["dim"] + p["tokens"] * p["dim"],
            member=lambda p: f"MgirClassTokenPosition({p['dim']}, {p['tokens']})",
            call=_call("x"),
            helpers=("MgirClassTokenPosition",),
            color="#007AFF",
            inline=["tokens"],
        ),
    ]


if "pack.ssm.DiagonalSSM@1" not in COMPONENTS:
    register(pack_components(), PACK_CATEGORIES)
