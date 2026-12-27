"""Our own multi-head attention and Transformer layer: the modules behind ``core.attn.*`` in the generated code.

They replace ``nn.MultiheadAttention``, ``nn.TransformerEncoderLayer`` and ``nn.TransformerDecoderLayer`` one for one:
the same parameters under the same names and in the same order, with the same starting values. A checkpoint or an
optimizer state saved with torch's layers loads into these, and the same seed gives the same model.
"""

from __future__ import annotations

from backend.core.engines.model_studio.component_packs import HELPERS

ATTENTION_HELPER = "MgirMultiheadAttention"
LAYER_HELPER = "MgirTransformerLayer"

HELPERS.update(
    {
        ATTENTION_HELPER: '''class MgirMultiheadAttention(nn.Module):
    """Multi-head attention over [B, T, E]. Queries come from x; keys and values come from context [B, S, kdim], or
    from x itself when there is no context. Set ``keep_weights`` to store the last attention map, [B, heads, T, S]."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        kdim: int | None = None,
        causal: bool = False,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim, self.num_heads, self.causal, self.dropout = embed_dim, num_heads, causal, dropout
        self.keep_weights, self.attention = False, None
        self.packed = kdim is None or kdim == embed_dim
        if self.packed:  # the query, key and value projections in one matrix
            self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        else:
            self.q_proj_weight = nn.Parameter(torch.empty(embed_dim, embed_dim))
            self.k_proj_weight = nn.Parameter(torch.empty(embed_dim, kdim))
            self.v_proj_weight = nn.Parameter(torch.empty(embed_dim, kdim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim)) if bias else None
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        if bias:
            nn.init.zeros_(self.out_proj.bias)
        for weight in self.projections():
            nn.init.xavier_uniform_(weight)

    def projections(self) -> list[torch.Tensor]:
        if self.packed:
            return [self.in_proj_weight]
        return [self.q_proj_weight, self.k_proj_weight, self.v_proj_weight]

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T, E] to [B, heads, T, E / heads]."""
        return x.unflatten(-1, (self.num_heads, self.embed_dim // self.num_heads)).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source = x if context is None else context
        weights = self.in_proj_weight.chunk(3) if self.packed else self.projections()
        biases = (None, None, None) if self.in_proj_bias is None else self.in_proj_bias.chunk(3)
        q, k, v = (
            self.split_heads(nn.functional.linear(inputs, weight, bias))
            for inputs, weight, bias in zip((x, source, source), weights, biases)
        )
        # torch has a faster kernel for a causal mask on its own, which it builds itself
        fast = self.causal and key_padding_mask is None and not self.keep_weights
        visible = None if fast else self.visible(q.shape[-2], k.shape[-2], key_padding_mask, x.device)
        dropout = self.dropout if self.training else 0.0
        if self.keep_weights:
            y = self.attend(q, k, v, visible, dropout)
        else:  # the same sum as attend(), in one fused call
            y = nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=visible, dropout_p=dropout, is_causal=fast
            )
        return self.out_proj(y.transpose(1, 2).flatten(2))

    def visible(
        self, steps: int, positions: int, key_padding_mask: torch.Tensor | None, device: torch.device
    ) -> torch.Tensor | None:
        """True where a query may look: not at padding (True in key_padding_mask) and, when causal, not ahead."""
        mask = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]
        if self.causal:
            past = torch.ones(steps, positions, dtype=torch.bool, device=device).tril()
            mask = past if mask is None else mask & past
        return mask

    def attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, visible: torch.Tensor | None, dropout: float
    ) -> torch.Tensor:
        """softmax(q k^T / sqrt(d)) v, keeping the softmax."""
        scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
        if visible is not None:
            scores = scores.masked_fill(~visible, float("-inf"))
        weights = scores.softmax(dim=-1)
        self.attention = weights.detach()
        return nn.functional.dropout(weights, dropout) @ v''',
        LAYER_HELPER: '''class MgirTransformerLayer(nn.Module):
    """One Transformer layer over [B, T, D]: self-attention, cross-attention to memory [B, S, D] when it is on, and a
    feed-forward block. Each part adds its result to its input, with LayerNorm before it (pre-norm) or after the sum."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        norm_first: bool = False,
        causal: bool = False,
        cross_attention: bool = False,
    ) -> None:
        super().__init__()
        self.norm_first, self.cross_attention = norm_first, cross_attention
        self.self_attn = MgirMultiheadAttention(d_model, nhead, causal=causal, dropout=dropout)
        if cross_attention:
            self.multihead_attn = MgirMultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        if cross_attention:
            self.norm3 = nn.LayerNorm(d_model)
        self.activation = {"relu": nn.functional.relu, "gelu": nn.functional.gelu}[activation]
        self.dropout = nn.Dropout(dropout)

    def feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None) -> torch.Tensor:
        parts = [(self.norm1, self.self_attn)]
        if self.cross_attention:
            parts.append((self.norm2, lambda y: self.multihead_attn(y, memory)))
        parts.append((self.norm3 if self.cross_attention else self.norm2, self.feed_forward))
        for norm, part in parts:
            if self.norm_first:
                x = x + self.dropout(part(norm(x)))
            else:
                x = norm(x + self.dropout(part(x)))
        return x''',
    }
)
