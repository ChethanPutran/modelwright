"""The plugin's components and starter graphs: counts and shapes agree with the generated PyTorch, and every weight of a
template learns. Nothing is trained here."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from model_studio.test_component_packs import test_pack_component_matches_pytorch as check_component
from model_studio.test_language_components import _build
from model_studio.test_modern_components import IMAGE_TOKENS, _module
from model_studio.test_modern_components import test_count_and_shape_agree_with_pytorch as check_block

from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.validator import analyze

COND = ("float32", ["B", 16])
BLOCKS = [
    (
        "pack.diffusion.DiTBlock@1",
        {"d_model": 16, "num_heads": 4, "hidden": 24},
        {"x": IMAGE_TOKENS, "cond": COND},
        (2, 16, 16),
    ),
    (
        "pack.diffusion.LoopedDiT@1",
        {"d_model": 16, "num_heads": 4, "hidden": 24, "layers": 2, "loops": 3},
        {"x": IMAGE_TOKENS, "cond": COND},
        (2, 16, 16),
    ),
]
PARTS = [
    ("pack.diffusion.TimestepEmbedding@1", {"dim": 9, "hidden": 16}, {"t": ("int64", ["B"])}, [3, 16]),
    ("pack.vae.Reparameterize@1", {}, {"mu": ("float32", ["B", 5]), "logvar": ("float32", ["B", 5])}, [3, 5]),
    ("pack.vae.GaussianKL@1", {}, {"mu": ("float32", ["B", 5]), "logvar": ("float32", ["B", 5])}, []),
]


@pytest.mark.parametrize(("op", "params", "inputs", "shape"), PARTS, ids=[c[0] for c in PARTS])
def test_a_part_agrees_with_pytorch(op: str, params: dict[str, Any], inputs: Any, shape: list[int]) -> None:
    check_component(op, params, inputs, shape)


@pytest.mark.parametrize(("op", "params", "inputs", "shape"), BLOCKS, ids=[c[0] for c in BLOCKS])
def test_a_block_agrees_with_pytorch(op: str, params: dict[str, Any], inputs: Any, shape: tuple[int, ...]) -> None:
    check_block(op, params, inputs, shape)


def test_a_new_dit_block_is_the_identity_until_its_gates_open() -> None:
    model = _module(*BLOCKS[0][:3])
    x, cond = torch.randn(2, 16, 16), torch.randn(2, 16)
    assert torch.equal(model(x, cond), x)
    modulation = next(m for name, m in model.named_modules() if name.endswith("modulation"))
    torch.nn.init.normal_(modulation.weight)
    assert not torch.allclose(model(x, cond), x)
    assert not torch.allclose(model(x, cond), model(x, cond + 1))


def check_gradients(template_id: str) -> None:
    """The starter graph of a generator or an autoencoder is valid, keeps the size of its sample and trains every weight."""
    template = get_template(template_id)
    assert template is not None
    package = ModelPackage.model_validate(template["package"])
    a = analyze(package)
    assert not a.errors, [d.message for d in a.errors]
    torch.manual_seed(0)
    model = _build(package)
    inputs = package.definitions["Model"].inputs
    sample = torch.randn(2, *(int(d) for d in inputs[0].type.shape[1:]))
    if template["task_id"] == "vae":
        recon, mu, logvar = model(sample)
        assert recon.shape == sample.shape and mu.shape == logvar.shape
        loss = recon.square().mean() + mu.square().mean() + logvar.square().mean()
    else:
        for module in model.modules():  # open the zero-initialised gates and output so gradients reach every layer
            if isinstance(module, torch.nn.Linear) and not module.weight.any():
                torch.nn.init.normal_(module.weight, std=0.02)
        given = [torch.tensor([3.0, 40.0])]
        for extra in inputs[2:]:  # a source clip, an instruction
            given.append(torch.randn(sample.shape) if extra.name == "source" else torch.randint(0, 259, (2, 12)))
        out = model(sample, *given)
        assert out.shape == sample.shape
        loss = out.square().mean()
    loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_the_diffusion_transformer_passes_gradients_to_every_weight() -> None:
    check_gradients("tiny_dit")
