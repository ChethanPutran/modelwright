"""Graph-network component pack: graph attention (GATv2), graph isomorphism (GIN), a graph Transformer and a readout.

A batch of graphs is dense: node features ``x [B, N, F]`` and links ``adj [B, N, N]`` (1 where two nodes are linked),
both padded with zeros to the largest graph, and ``mask [B, N]`` with 1 for real nodes. Padded nodes have no links, so
message passing cannot reach them; the layers that look at every node take the mask. The ``records`` program makes all
three from a record's node rows and edge list.
"""

from __future__ import annotations

from backend.core.engines.model_studio.component_packs import _call, _graph_conv
from backend.core.engines.model_studio.components import (
    Component,
    Inputs,
    Param,
    Params,
    PortSpec,
    expect_floating,
    expect_rank,
)
from backend.core.engines.model_studio.shapes import ShapeEnv, ShapeError, TensorType, fmt_shape

HELPERS: dict[str, str] = {
    "MgirGraphAttention": '''class MgirGraphAttention(nn.Module):
    """Graph attention (GATv2): every node takes a weighted sum over its neighbours and itself, and learns the weights.
    x [B, N, F], adj [B, N, N] -> [B, N, heads * head_features]."""

    def __init__(self, in_features: int, head_features: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.receive = nn.Linear(in_features, heads * head_features)
        self.send = nn.Linear(in_features, heads * head_features)
        self.score = nn.Parameter(torch.empty(heads, head_features))
        nn.init.xavier_uniform_(self.score)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        to = self.receive(x).unflatten(-1, (self.heads, -1))
        sent = self.send(x).unflatten(-1, (self.heads, -1))
        pairs = nn.functional.leaky_relu(to.unsqueeze(2) + sent.unsqueeze(1), 0.2)  # [B, N, N, heads, features]
        linked = (adj > 0) | torch.eye(adj.shape[-1], dtype=torch.bool, device=adj.device)
        scores = (pairs * self.score).sum(-1).masked_fill(~linked.unsqueeze(-1), float("-inf"))
        return torch.einsum("bijh,bjhf->bihf", scores.softmax(dim=2), sent).flatten(2)''',
    "MgirGraphIsomorphism": '''class MgirGraphIsomorphism(nn.Module):
    """Graph isomorphism layer (GIN): an MLP on each node plus the sum of its neighbours, so counts are not lost.
    x [B, N, F], adj [B, N, N] -> [B, N, out]."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(()))
        self.mlp = nn.Sequential(nn.Linear(in_features, out_features), nn.ReLU(), nn.Linear(out_features, out_features))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return self.mlp((1 + self.eps) * x + adj.to(x.dtype) @ x)''',
    "MgirGraphTransformerLayer": '''class MgirGraphTransformerLayer(nn.Module):
    """Pre-norm Transformer layer over the nodes of a graph (Graphormer style): every node attends to every other, and
    each head learns what a distance of 0, 1, 2, ... links is worth. x [B, N, D], adj [B, N, N], mask [B, N]."""

    def __init__(self, dim: int, heads: int, hidden: int, max_hops: int = 4) -> None:
        super().__init__()
        self.heads, self.max_hops = heads, max_hops
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.distance = nn.Embedding(max_hops + 2, heads)  # the last entry: further away, or not connected
        nn.init.zeros_(self.distance.weight)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def hops(self, adj: torch.Tensor) -> torch.Tensor:
        """Links on the shortest way between two nodes, at most max_hops + 1: [B, N, N]."""
        links = (adj > 0).float()
        reached = torch.eye(adj.shape[-1], device=adj.device).expand_as(links)
        hops = torch.zeros_like(links, dtype=torch.long)
        for _ in range(self.max_hops + 1):
            hops = hops + (reached == 0)
            reached = ((reached + reached @ links) > 0).float()
        return hops

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, -1))
        bias = self.distance(self.hops(adj)).permute(0, 3, 1, 2)
        if mask is not None:  # nobody listens to padding
            bias = bias.masked_fill(mask[:, None, None, :] == 0, torch.finfo(bias.dtype).min)
        y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(y.transpose(1, 2).flatten(2))
        return x + self.mlp(self.norm2(x))''',
    "MgirGraphReadout": '''class MgirGraphReadout(nn.Module):
    """One vector per graph from its nodes: x [B, N, D] and mask [B, N] -> [B, D]."""

    def __init__(self, mode: str = "mean") -> None:
        super().__init__()
        self.mode = mode

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        real = x.new_ones(x.shape[:2]) if mask is None else mask.to(x.dtype)
        if self.mode == "max":
            return x.masked_fill(real.unsqueeze(-1) == 0, torch.finfo(x.dtype).min).amax(1)
        total = (x * real.unsqueeze(-1)).sum(1)
        return total if self.mode == "sum" else total / real.sum(1, keepdim=True).clamp(min=1)''',
}


def _attention(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    return _graph_conv(env, {**p, "out_features": int(p["heads"]) * int(p["head_features"])}, i)


def _check_mask(env: ShapeEnv, x: TensorType, mask: TensorType | None) -> None:
    if mask is None:
        return
    expect_rank(mask, (2,), "mask", "[B, N]")
    if env.equal(mask.shape[1], x.shape[1], "graph nodes") is False:
        raise ShapeError("E-SHAPE-002", f"mask must be [B, N] for x {fmt_shape(x)}; got {fmt_shape(mask)}", port="mask")


def _transformer(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    dim = int(p["dim"])
    out = _graph_conv(env, {"in_features": dim, "out_features": dim}, {"x": i["x"], "adj": i["adj"]})
    _check_mask(env, i["x"], i.get("mask"))
    return out


def _transformer_count(p: Params) -> int:
    d, h = int(p["dim"]), int(p["hidden"])
    attention = 3 * d * d + 3 * d + d * d + d + (int(p["max_hops"]) + 2) * int(p["heads"])
    return 4 * d + attention + (d * h + h) + (h * d + d)


def _readout(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
    x = i["x"]
    expect_rank(x, (3,), "x", "[B, N, D]")
    expect_floating(x, "x", "Graph readout")
    _check_mask(env, x, i.get("mask"))
    return {"out": x.with_shape([x.shape[0], x.shape[2]])}


COLOR = "#16a34a"
_X = PortSpec("x", rank="[B, N, F]")
_ADJ = PortSpec("adj", dtype="any", rank="[B, N, N]")
_MASK = PortSpec("mask", dtype="any", rank="[B, N]", optional=True)


def graph_components() -> list[Component]:
    features = Param("in_features", "int", minimum=1, description="Node features F", infer_from="x:-1")
    return [
        Component(
            id="pack.gnn.GraphAttention",
            version=1,
            category="graph",
            label="Graph attention",
            summary="GATv2 layer: each node weighs its neighbours; x [B, N, F], adj [B, N, N] to [B, N, heads * features]",
            inputs=[_X, _ADJ],
            outputs=["out"],
            params=[
                features,
                Param("head_features", "int", minimum=1, description="Output features of each head", suggested=16),
                Param("heads", "int", default=4, minimum=1, description="Attention heads, side by side in the output"),
            ],
            rule=_attention,
            count=lambda p: (
                2 * (p["in_features"] + 1) * p["heads"] * p["head_features"] + p["heads"] * p["head_features"]
            ),
            member=lambda p: f"MgirGraphAttention({p['in_features']}, {p['head_features']}, heads={p['heads']})",
            call=_call("x", "adj"),
            helpers=("MgirGraphAttention",),
            helper_sources={"MgirGraphAttention": HELPERS["MgirGraphAttention"]},
            color=COLOR,
            inline=["head_features", "heads"],
        ),
        Component(
            id="pack.gnn.GraphIsomorphism",
            version=1,
            category="graph",
            label="Graph isomorphism (GIN)",
            summary="GIN layer: an MLP on each node plus the sum of its neighbours; to [B, N, out]",
            inputs=[_X, _ADJ],
            outputs=["out"],
            params=[
                features,
                Param("out_features", "int", minimum=1, description="Output features", suggested=64),
            ],
            rule=_graph_conv,
            count=lambda p: (
                1 + (p["in_features"] + 1) * p["out_features"] + (p["out_features"] + 1) * p["out_features"]
            ),
            member=lambda p: f"MgirGraphIsomorphism({p['in_features']}, {p['out_features']})",
            call=_call("x", "adj"),
            helpers=("MgirGraphIsomorphism",),
            helper_sources={"MgirGraphIsomorphism": HELPERS["MgirGraphIsomorphism"]},
            color=COLOR,
            inline=["out_features"],
        ),
        Component(
            id="pack.gnn.GraphTransformerLayer",
            version=1,
            category="graph",
            label="Graph Transformer layer",
            summary="Every node attends to every other; each head learns what a distance in links is worth",
            inputs=[PortSpec("x", rank="[B, N, D]"), _ADJ, _MASK],
            outputs=["out"],
            params=[
                Param("dim", "int", minimum=1, description="Node width D", infer_from="x:-1"),
                Param("heads", "int", default=4, minimum=1, description="Attention heads"),
                Param("hidden", "int", minimum=1, description="Width of the feed-forward block", suggested=128),
                Param("max_hops", "int", default=4, minimum=1, maximum=16, description="Largest distance told apart"),
            ],
            rule=_transformer,
            count=_transformer_count,
            member=lambda p: (
                f"MgirGraphTransformerLayer({p['dim']}, {p['heads']}, {p['hidden']}, max_hops={p['max_hops']})"
            ),
            call=_call("x", "adj", "mask"),
            checks=[(lambda p: p["dim"] % p["heads"] == 0, "dim must be a multiple of heads", "heads")],
            helpers=("MgirGraphTransformerLayer",),
            helper_sources={"MgirGraphTransformerLayer": HELPERS["MgirGraphTransformerLayer"]},
            color=COLOR,
            inline=["heads", "max_hops"],
        ),
        Component(
            id="pack.gnn.GraphReadout",
            version=1,
            category="graph",
            label="Graph readout",
            summary="One vector per graph: the mean, sum or maximum over its real nodes",
            inputs=[PortSpec("x", rank="[B, N, D]"), _MASK],
            outputs=["out"],
            params=[
                Param(
                    "mode", "enum", default="mean", options=["mean", "sum", "max"], description="How nodes are joined"
                )
            ],
            rule=_readout,
            member=lambda p: f"MgirGraphReadout({p['mode']!r})",
            call=_call("x", "mask"),
            helpers=("MgirGraphReadout",),
            helper_sources={"MgirGraphReadout": HELPERS["MgirGraphReadout"]},
            color=COLOR,
            inline=["mode"],
        ),
    ]
