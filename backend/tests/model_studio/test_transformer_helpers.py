"""Our own attention and Transformer layer against torch's: the same names, starting values, results and gradients."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.component_packs import HELPERS
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template, listed
from backend.core.engines.model_studio.validator import analyze

WIDTH, HEADS = 16, 4


def _ours(name: str, *args: Any, **kwargs: Any) -> torch.nn.Module:
    scope: dict[str, Any] = {"torch": torch, "nn": torch.nn}
    for helper in ("MgirMultiheadAttention", "MgirTransformerLayer"):
        exec(compile(HELPERS[helper], f"<{helper}>", "exec"), scope)
    module: torch.nn.Module = scope[name](*args, **kwargs)
    return module


def _same_start(ours: torch.nn.Module, theirs: torch.nn.Module) -> None:
    mine, torchs = list(ours.named_parameters()), list(theirs.named_parameters())
    assert [n for n, _ in mine] == [n for n, _ in torchs]  # an optimizer state refers to parameters by position
    for (name, a), (_, b) in zip(mine, torchs, strict=True):
        assert torch.equal(a, b), name


def _same_gradients(ours: torch.nn.Module, theirs: torch.nn.Module, y: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.allclose(y, expected, atol=1e-5)
    y.square().sum().backward()
    expected.square().sum().backward()
    for (name, a), (_, b) in zip(ours.named_parameters(), theirs.named_parameters(), strict=True):
        assert a.grad is not None and b.grad is not None, name
        assert torch.allclose(a.grad, b.grad, atol=1e-3, rtol=1e-3), name


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("kdim", [WIDTH, 12])
def test_cross_attention_equals_torch(kdim: int, bias: bool) -> None:
    torch.manual_seed(1)
    theirs = torch.nn.MultiheadAttention(WIDTH, HEADS, kdim=kdim, vdim=kdim, bias=bias, batch_first=True)
    torch.manual_seed(1)
    ours = _ours("MgirMultiheadAttention", WIDTH, HEADS, kdim=kdim, bias=bias)
    _same_start(ours, theirs)
    x, context = torch.randn(2, 5, WIDTH), torch.randn(2, 7, kdim)
    padding = torch.zeros(2, 7, dtype=torch.bool)
    padding[0, 4:] = True
    expected = theirs(x, context, context, key_padding_mask=padding, need_weights=False)[0]
    _same_gradients(ours, theirs, ours(x, context, padding), expected)


@pytest.mark.parametrize("causal", [True, False])
def test_kept_weights_are_torchs_and_do_not_change_the_result(causal: bool) -> None:
    theirs = torch.nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
    ours = _ours("MgirMultiheadAttention", WIDTH, HEADS, causal=causal)
    ours.load_state_dict(theirs.state_dict())
    x = torch.randn(2, 6, WIDTH)
    padding = torch.zeros(2, 6, dtype=torch.bool)
    padding[1, 5:] = True
    fused = ours(x, None, padding)
    assert ours.attention is None
    ours.keep_weights = True
    assert torch.allclose(ours(x, None, padding), fused, atol=1e-5)
    later = torch.ones(6, 6, dtype=torch.bool).triu(1) if causal else None
    weights = theirs(x, x, x, attn_mask=later, key_padding_mask=padding, average_attn_weights=False)[1]
    assert torch.allclose(ours.attention, weights, atol=1e-5)


@pytest.mark.parametrize("cross", [True, False])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("norm_first", [True, False])
@pytest.mark.parametrize("activation", ["relu", "gelu"])
def test_a_layer_equals_torch(activation: str, norm_first: bool, causal: bool, cross: bool) -> None:
    cls = torch.nn.TransformerDecoderLayer if cross else torch.nn.TransformerEncoderLayer
    options: dict[str, Any] = {"dropout": 0.0, "activation": activation, "norm_first": norm_first}
    torch.manual_seed(2)
    theirs = cls(WIDTH, HEADS, 32, batch_first=True, **options)
    torch.manual_seed(2)
    ours = _ours("MgirTransformerLayer", WIDTH, HEADS, 32, causal=causal, cross_attention=cross, **options)
    _same_start(ours, theirs)
    x, memory = torch.randn(2, 6, WIDTH), torch.randn(2, 4, WIDTH)
    mask = torch.nn.Transformer.generate_square_subsequent_mask(6) if causal else None
    if cross:
        _same_gradients(ours, theirs, ours(x, memory), theirs(x, memory, tgt_mask=mask))
    else:
        _same_gradients(ours, theirs, ours(x), theirs(x, src_mask=mask))


def test_dropout_acts_in_training_only() -> None:
    layer = _ours("MgirTransformerLayer", WIDTH, HEADS, 32, dropout=0.5)
    x = torch.randn(2, 6, WIDTH)
    assert not torch.allclose(layer(x), layer(x))
    layer.eval()
    assert torch.equal(layer(x), layer(x))


def test_no_template_generates_torchs_attention() -> None:
    for template in listed():
        found = get_template(template.id)
        assert found is not None
        source = generate(analyze(ModelPackage.model_validate(found["package"])))["files"]["model.py"]
        assert "nn.MultiheadAttention" not in source and "nn.Transformer" not in source, template.id


def test_an_int8_decoder_layer_answers_like_the_original() -> None:
    layer = _ours("MgirTransformerLayer", WIDTH, HEADS, 32, causal=True, cross_attention=True).eval()
    x, memory = torch.randn(2, 6, WIDTH), torch.randn(2, 4, WIDTH)
    expected = layer(x, memory)
    names = graph_runtime.linear_layer_names(layer)
    assert set(names) == {"self_attn.out_proj", "multihead_attn.out_proj", "linear1", "linear2"}
    assert torch.allclose(graph_runtime.quantize_dynamic(layer, names)(x, memory), expected, atol=0.1)
