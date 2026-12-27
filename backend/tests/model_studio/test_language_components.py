"""Language-model components (B2): parameter counts and shapes agree with PyTorch, and each layer computes what it says.

Parity is checked against ``torch.nn`` where a class exists and against independent formulas otherwise (RoPE as a
complex rotation, grouped-query attention as full attention with repeated key/value weights)."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.component_packs import HELPERS
from backend.core.engines.model_studio.components import catalog
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import Analysis, analyze

torch.manual_seed(0)

SEQ = ("float32", ["B", "T", 16])


def _package(
    op: str,
    params: dict[str, Any],
    inputs: dict[str, tuple[str, list[Any]]],
    outputs: tuple[str, ...] = ("out",),
    symbols: dict[str, Any] | None = None,
) -> ModelPackage:
    """One node fed by graph inputs of the given types; each of its outputs is a graph output."""
    return ModelPackage.model_validate(
        {
            "name": "lm_probe",
            "symbols": symbols or {"B": {"example": 2}, "T": {"example": 5, "max": 8}},
            "submodels": {"model": {"definition": "Model"}},
            "definitions": {
                "Model": {
                    "inputs": [{"name": n, "type": {"dtype": d, "shape": s}} for n, (d, s) in inputs.items()],
                    "outputs": [{"name": f"y_{o}"} for o in outputs],
                    "nodes": [{"id": "layer", "op": op, "params": params}],
                    "edges": [
                        *({"src": f"$in:{n}", "dst": f"layer:{n}"} for n in inputs),
                        *({"src": f"layer:{o}", "dst": f"$out:y_{o}"} for o in outputs),
                    ],
                }
            },
        }
    )


def _build(package: ModelPackage) -> torch.nn.Module:
    module = types.ModuleType("lm_generated")
    exec(compile(generate(analyze(package))["files"]["model.py"], "<generated>", "exec"), module.__dict__)
    return module.build_model()


def _concrete(a: Analysis, output: str) -> list[int | None]:
    return [a.env.concrete(d) for d in a.types[a.output_sources[output].key].shape]


def _helper(name: str) -> type[torch.nn.Module]:
    scope: dict[str, Any] = {"torch": torch, "nn": torch.nn}
    exec(compile(HELPERS[name], f"<{name}>", "exec"), scope)
    return scope[name]


CASES = [
    ("core.attn.MultiheadSelfAttention@1", {"embed_dim": 16, "num_heads": 4, "causal": True}, {"x": SEQ}),
    (
        "core.attn.MultiheadSelfAttention@1",
        {"embed_dim": 16, "num_heads": 4, "num_kv_heads": 2, "rope": True},
        {"x": SEQ},
    ),
    (
        "core.attn.MultiheadSelfAttention@1",
        {"embed_dim": 16, "num_heads": 4, "num_kv_heads": 1, "bias": False},
        {"x": SEQ},
    ),
    (
        "core.attn.CrossAttention@1",
        {"embed_dim": 16, "kdim": 12, "num_heads": 4},
        {"x": SEQ, "context": ("float32", ["B", 7, 12])},
    ),
    ("core.attn.TransformerDecoderLayer@1", {"d_model": 16, "nhead": 4, "dim_feedforward": 32}, {"x": SEQ}),
    (
        "core.attn.TransformerDecoderLayer@1",
        {"d_model": 16, "nhead": 4, "dim_feedforward": 32, "cross_attention": True, "norm_first": False},
        {"x": SEQ, "memory": ("float32", ["B", 7, 16])},
    ),
    ("core.nn.PositionalEmbedding@1", {"max_len": 8, "dim": 16}, {"x": SEQ}),
    ("core.nn.SinusoidalPositionalEncoding@1", {"dim": 16}, {"x": SEQ}),
    ("core.nn.GatedMLP@1", {"dim": 16, "hidden": 24, "activation": "geglu", "bias": True}, {"x": SEQ}),
    ("pack.ssm.MambaBlock@1", {"d_model": 16, "d_state": 4, "d_conv": 3}, {"x": SEQ}),
]


@pytest.mark.parametrize(("op", "params", "inputs"), CASES)
def test_count_and_shape_agree_with_pytorch(op: str, params: dict[str, Any], inputs: dict[str, Any]) -> None:
    package = _package(op, params, inputs)
    a = analyze(package)
    assert not a.errors, [d.message for d in a.errors]
    model = _build(package)
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    tensors = [
        torch.randn(2 if d[0] == "B" else d[0], *[5 if s == "T" else s for s in d[1:]]) for _, d in inputs.values()
    ]
    out = model(*tensors)
    assert list(out.shape) == _concrete(a, "y_out")


def test_mixture_of_experts_count_shape_and_balanced_loss() -> None:
    package = _package(
        "pack.moe.MixtureOfExperts@1", {"dim": 16, "hidden": 24, "num_experts": 4}, {"x": SEQ}, ("out", "aux_loss")
    )
    a = analyze(package)
    assert not a.errors
    model = _build(package)
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    out, aux = model(torch.randn(2, 5, 16))
    assert out.shape == (2, 5, 16)
    assert aux.shape == ()
    assert 0.0 < aux.item() <= 4.0  # can be under 1 when the load and the mean probabilities disagree (ISS-0609)
    assert _concrete(a, "y_aux_loss") == []


def test_every_expert_with_no_capacity_limit_is_the_weighted_sum() -> None:
    moe = _helper("MgirMixtureOfExperts")(8, 12, 3, top_k=3, capacity_factor=0.0)
    x = torch.randn(10, 8)
    probs = moe.router(x).softmax(-1)
    expected = sum(probs[:, [i]] * expert(x) for i, expert in enumerate(moe.experts))
    assert torch.allclose(moe(x)[0], expected, atol=1e-5)


def test_load_balancing_loss_is_one_for_an_even_router_and_grows_when_one_expert_takes_all() -> None:
    moe = _helper("MgirMixtureOfExperts")(8, 12, 4, top_k=1)
    x = torch.rand(10, 8) + 0.1
    with torch.no_grad():
        moe.router.weight.zero_()
        assert moe(x)[1].item() == pytest.approx(1.0)
        moe.router.weight[0] = 100.0  # positive inputs all pick expert 0
        assert moe(x)[1].item() == pytest.approx(4.0)


def test_tokens_past_an_experts_capacity_skip_it() -> None:
    moe = _helper("MgirMixtureOfExperts")(8, 12, 2, top_k=1, capacity_factor=0.5)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0] = 1.0  # positive inputs all pick expert 0
    out, _ = moe(torch.rand(8, 8) + 0.1)
    dropped = (out.abs().sum(-1) == 0).sum().item()
    assert dropped == 6  # capacity ceil(0.5 * 8 * 1 / 2) = 2 tokens; the other 6 get nothing


def test_self_attention_without_extras_still_uses_multihead_attention() -> None:
    model = _build(_package("core.attn.MultiheadSelfAttention@1", {"embed_dim": 16, "num_heads": 4}, {"x": SEQ}))
    assert isinstance(model.layer, torch.nn.MultiheadAttention)
    source = generate(
        analyze(_package("core.attn.MultiheadSelfAttention@1", {"embed_dim": 16, "num_heads": 4}, {"x": SEQ}))
    )
    assert "class MgirAttention" not in source["files"]["model.py"]


def _copy_mha(mine: torch.nn.Module, mha: torch.nn.MultiheadAttention) -> None:
    q, k, v = mha.in_proj_weight.chunk(3)
    qb, kb, vb = mha.in_proj_bias.chunk(3)
    with torch.no_grad():
        for proj, w, b in ((mine.q_proj, q, qb), (mine.k_proj, k, kb), (mine.v_proj, v, vb)):
            proj.weight.copy_(w)
            proj.bias.copy_(b)
        mine.out_proj.weight.copy_(mha.out_proj.weight)
        mine.out_proj.bias.copy_(mha.out_proj.bias)


@pytest.mark.parametrize("causal", [False, True])
def test_attention_helper_equals_multihead_attention(causal: bool) -> None:
    mha = torch.nn.MultiheadAttention(16, 4, batch_first=True).eval()
    mine = _helper("MgirAttention")(16, 4, 4, causal=causal).eval()
    _copy_mha(mine, mha)
    x = torch.randn(2, 6, 16)
    mask = torch.nn.Transformer.generate_square_subsequent_mask(6) if causal else None
    expected = mha(x, x, x, attn_mask=mask, need_weights=False)[0]
    assert torch.allclose(mine(x), expected, atol=1e-5)


def test_causal_self_attention_on_multihead_attention_hides_the_future() -> None:
    model = _build(
        _package("core.attn.MultiheadSelfAttention@1", {"embed_dim": 16, "num_heads": 4, "causal": True}, {"x": SEQ})
    ).eval()
    x = torch.randn(1, 6, 16)
    changed = x.clone()
    changed[:, -1] += 1.0
    assert torch.allclose(model(x)[:, :-1], model(changed)[:, :-1], atol=1e-6)
    assert not torch.allclose(model(x)[:, -1], model(changed)[:, -1])


def test_grouped_query_attention_equals_full_attention_with_repeated_heads() -> None:
    cls = _helper("MgirAttention")
    gqa, full = cls(16, 4, 2).eval(), cls(16, 4, 4).eval()
    with torch.no_grad():
        full.q_proj.load_state_dict(gqa.q_proj.state_dict())
        full.out_proj.load_state_dict(gqa.out_proj.state_dict())
        for name in ("k_proj", "v_proj"):
            src, dst = getattr(gqa, name), getattr(full, name)
            dst.weight.copy_(src.weight.view(2, 4, 16).repeat_interleave(2, dim=0).reshape(16, 16))
            dst.bias.copy_(src.bias.view(2, 4).repeat_interleave(2, dim=0).reshape(16))
    x = torch.randn(2, 5, 16)
    assert torch.allclose(gqa(x), full(x), atol=1e-5)


def test_rotary_positions_equal_a_complex_rotation() -> None:
    attn = _helper("MgirAttention")(16, 2, 2, rope=True, rope_base=100.0)
    x = torch.randn(1, 2, 5, 8)
    half = 4
    angles = torch.arange(5.0)[:, None] * 100.0 ** (-torch.arange(half) / half)
    rotated = torch.complex(x[..., :half], x[..., half:]) * torch.polar(torch.ones_like(angles), angles)
    expected = torch.cat((rotated.real, rotated.imag), dim=-1)
    assert torch.allclose(attn.rotate(x), expected, atol=1e-5)


def test_mamba_is_causal() -> None:
    model = _build(_package("pack.ssm.MambaBlock@1", {"d_model": 16, "d_state": 4}, {"x": SEQ})).eval()
    x = torch.randn(1, 6, 16)
    changed = x.clone()
    changed[:, 3:] += 1.0
    assert torch.allclose(model(x)[:, :3], model(changed)[:, :3], atol=1e-6)
    assert not torch.allclose(model(x)[:, 3:], model(changed)[:, 3:])


def test_gated_mlp_is_down_of_gate_times_up() -> None:
    mlp = _helper("MgirGatedMLP")(8, 12)
    x = torch.randn(3, 8)
    expected = mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    assert torch.allclose(mlp(x), expected)


def test_sinusoidal_positions_match_the_formula() -> None:
    enc = _helper("MgirSinusoidalPositions")(6)
    out = enc(torch.zeros(1, 4, 6))[0]
    pos, i = 3, 1  # dims 2 and 3 use rate 10000^(-2/6)
    rate = 10000.0 ** (-2 * i / 6)
    assert out[pos, 2].item() == pytest.approx(torch.sin(torch.tensor(pos * rate)).item(), abs=1e-6)
    assert out[pos, 3].item() == pytest.approx(torch.cos(torch.tensor(pos * rate)).item(), abs=1e-6)


def test_positional_embedding_checks_the_longest_sequence() -> None:
    too_short = analyze(_package("core.nn.PositionalEmbedding@1", {"max_len": 6, "dim": 16}, {"x": SEQ}))
    assert any("max_len is 6" in d.message for d in too_short.errors)
    unbounded = analyze(
        _package(
            "core.nn.PositionalEmbedding@1",
            {"max_len": 6, "dim": 16},
            {"x": SEQ},
            symbols={"B": {"example": 2}, "T": {"example": 5}},
        )
    )
    assert not unbounded.errors


def test_padding_mask_hides_padded_context() -> None:
    package = _package(
        "core.attn.CrossAttention@1",
        {"embed_dim": 16, "kdim": 16, "num_heads": 4},
        {"x": SEQ, "context": ("float32", ["B", 7, 16]), "key_padding_mask": ("bool", ["B", 7])},
    )
    a = analyze(package)
    assert not a.errors, [d.message for d in a.errors]
    model = _build(package).eval()
    x, context = torch.randn(1, 5, 16), torch.randn(1, 7, 16)
    mask = torch.tensor([[False] * 4 + [True] * 3])
    trimmed = model.layer(x, context[:, :4], context[:, :4], need_weights=False)[0]
    assert torch.allclose(model(x, context, mask), trimmed, atol=1e-5)


def test_cross_attention_mask_is_optional_and_flagged_in_the_catalog() -> None:
    entry = next(c for c in catalog()["components"] if c["id"] == "core.attn.CrossAttention@1")
    assert [p.get("optional", False) for p in entry["inputs"]] == [False, False, True]
    a = analyze(
        _package(
            "core.attn.CrossAttention@1",
            {"embed_dim": 16, "kdim": 12},
            {"x": SEQ, "context": ("float32", ["B", 7, 12])},
        )
    )
    assert not a.errors


def test_decoder_layer_memory_follows_cross_attention() -> None:
    missing = analyze(
        _package(
            "core.attn.TransformerDecoderLayer@1",
            {"d_model": 16, "nhead": 4, "cross_attention": True},
            {"x": SEQ},
        )
    )
    assert any("connect the encoder output to memory" in d.message for d in missing.errors)
    extra = analyze(
        _package(
            "core.attn.TransformerDecoderLayer@1",
            {"d_model": 16, "nhead": 4},
            {"x": SEQ, "memory": ("float32", ["B", 7, 16])},
        )
    )
    assert any("cross_attention is off" in d.message for d in extra.errors)


def test_causal_decoder_layer_hides_the_future() -> None:
    model = _build(
        _package("core.attn.TransformerDecoderLayer@1", {"d_model": 16, "nhead": 4, "dropout": 0.0}, {"x": SEQ})
    ).eval()
    x = torch.randn(1, 6, 16)
    changed = x.clone()
    changed[:, -1] += 1.0
    assert torch.allclose(model(x)[:, :-1], model(changed)[:, :-1], atol=1e-5)


# ---- weight tying --------------------------------------------------------------------------------------------------


def _tied(head_shares: str | None = "embed", out_features: int = 50) -> ModelPackage:
    head: dict[str, Any] = {
        "id": "head",
        "op": "core.nn.Linear",
        "params": {"in_features": 16, "out_features": out_features, "bias": False},
    }
    if head_shares:
        head["shares"] = head_shares
    return ModelPackage.model_validate(
        {
            "name": "tied",
            "symbols": {"B": {"example": 2}, "T": {"example": 5, "max": 8}},
            "submodels": {"model": {"definition": "Model"}},
            "definitions": {
                "Model": {
                    "inputs": [{"name": "ids", "type": {"dtype": "int64", "shape": ["B", "T"]}}],
                    "outputs": [{"name": "logits"}],
                    "nodes": [
                        {
                            "id": "embed",
                            "op": "core.nn.Embedding",
                            "params": {"num_embeddings": 50, "embedding_dim": 16},
                        },
                        head,
                    ],
                    "edges": [
                        {"src": "$in:ids", "dst": "embed:x"},
                        {"src": "embed:out", "dst": "head:x"},
                        {"src": "head:out", "dst": "$out:logits"},
                    ],
                }
            },
        }
    )


def test_a_tied_head_is_counted_once_and_shares_the_tensor() -> None:
    a = analyze(_tied())
    assert not a.errors, [d.message for d in a.errors]
    assert sum(a.param_counts.values()) == 50 * 16
    assert sum(analyze(_tied(None)).param_counts.values()) == 2 * 50 * 16
    model = _build(_tied())
    assert model.head.weight is model.embed.weight
    assert sum(p.numel() for p in model.parameters()) == 50 * 16


def test_a_tied_model_saves_one_copy_and_loads_back(tmp_path: Any) -> None:
    model = _build(_tied())
    state = model.state_dict()
    assert sorted(state) == ["embed.weight"]
    save_file({k: v.contiguous() for k, v in state.items()}, str(tmp_path / "w.safetensors"))
    fresh = _build(_tied())
    fresh.load_state_dict(load_file(str(tmp_path / "w.safetensors")))
    ids = torch.randint(0, 50, (2, 5))
    assert torch.equal(fresh(ids), model(ids))
    assert fresh.head.weight is fresh.embed.weight


def test_a_tied_model_still_quantizes_and_loads() -> None:
    model = _build(_tied())
    quantized = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    state = quantized.state_dict()
    again = torch.ao.quantization.quantize_dynamic(_build(_tied()), {torch.nn.Linear}, dtype=torch.qint8)
    again.load_state_dict(state)
    ids = torch.randint(0, 50, (2, 5))
    assert torch.allclose(again(ids), quantized(ids))


@pytest.mark.parametrize(
    ("package", "message"),
    [
        (_tied(out_features=40), "tied weights need the same shape"),
        (_tied("nowhere"), "not a node of this graph"),
        (_tied("head"), "cannot share its own weight"),
    ],
)
def test_bad_ties_are_reported(package: ModelPackage, message: str) -> None:
    errors = [d for d in analyze(package).errors if d.code == "E-STRUCT-011"]
    assert errors and message in errors[0].message


def test_enabled_if_is_still_refused() -> None:
    package = _tied()
    package.definitions["Model"].nodes[1].enabled_if = "true"
    assert any(d.code == "E-STRUCT-008" for d in analyze(package).errors)
