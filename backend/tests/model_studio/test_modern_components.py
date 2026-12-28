"""Recent-architecture components and templates: counts and shapes agree with the generated PyTorch, and each layer
does what sets it apart. Nothing is trained here: one forward (and backward) pass on small random tensors."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.templates_modern import modern_templates
from backend.core.engines.model_studio.templates_video import video_templates
from backend.core.engines.model_studio.validator import analyze

from .test_language_components import SEQ, _build, _package

IMAGE_TOKENS = ("float32", ["B", 16, 16])
COND = ("float32", ["B", 16])
CASES = [
    (
        "pack.loop.LoopedTransformer@1",
        {"d_model": 16, "num_heads": 4, "hidden": 24, "layers": 2, "loops": 3},
        {"x": SEQ},
        (2, 5, 16),
    ),
    ("pack.attn.LatentAttention@1", {"d_model": 16, "num_heads": 4, "kv_rank": 6}, {"x": SEQ}, (2, 5, 16)),
    ("pack.attn.DifferentialAttention@1", {"d_model": 16, "num_heads": 4}, {"x": SEQ}, (2, 5, 16)),
    (
        "pack.diffusion.DiTBlock@1",
        {"d_model": 16, "num_heads": 4, "hidden": 24},
        {"x": IMAGE_TOKENS, "cond": COND},
        (2, 16, 16),
    ),
    (
        "pack.vision.Unpatchify@1",
        {"dim": 16, "channels": 3, "patch_size": 2, "image_size": 8},
        {"x": IMAGE_TOKENS},
        (2, 3, 8, 8),
    ),
    (
        "pack.vision.UnpatchifyClip@1",
        {"dim": 16, "channels": 3, "patch_size": 4, "patch_frames": 2, "image_size": 8, "frames": 8},
        {"x": IMAGE_TOKENS},
        (2, 3, 8, 8, 8),
    ),
    (
        "pack.diffusion.LoopedDiT@1",
        {"d_model": 16, "num_heads": 4, "hidden": 24, "layers": 2, "loops": 3},
        {"x": IMAGE_TOKENS, "cond": COND},
        (2, 16, 16),
    ),
]


def _module(op: str, params: dict[str, Any], inputs: dict[str, Any]) -> torch.nn.Module:
    torch.manual_seed(0)
    return _build(_package(op, params, inputs)).eval()


@pytest.mark.parametrize(("op", "params", "inputs", "shape"), CASES)
def test_count_and_shape_agree_with_pytorch(
    op: str, params: dict[str, Any], inputs: dict[str, Any], shape: tuple[int, ...]
) -> None:
    a = analyze(_package(op, params, inputs))
    assert not a.errors, [d.message for d in a.errors]
    model = _module(op, params, inputs)
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    sizes = {"B": 2, "T": 5}
    out = model(*[torch.randn([sizes.get(s, s) for s in dims]) for _, dims in inputs.values()])
    assert tuple(out.shape) == shape
    assert [a.env.concrete(d) for d in a.types[a.output_sources["y_out"].key].shape] == list(shape)


@pytest.mark.parametrize(("op", "params"), [(c[0], c[1]) for c in CASES[:3]])
def test_a_causal_layer_never_reads_later_tokens(op: str, params: dict[str, Any]) -> None:
    model = _module(op, params, {"x": SEQ})
    x = torch.randn(1, 5, 16)
    changed = x.clone()
    changed[:, 3:] += 1.0
    before, after = model(x), model(changed)
    assert torch.allclose(before[:, :3], after[:, :3], atol=1e-5)
    assert not torch.allclose(before[:, 3:], after[:, 3:], atol=1e-3)


def test_more_loops_compute_more_with_the_same_weights() -> None:
    params = {"d_model": 16, "num_heads": 4, "hidden": 24, "layers": 1}
    one = _module("pack.loop.LoopedTransformer@1", {**params, "loops": 1}, {"x": SEQ})
    four = _module("pack.loop.LoopedTransformer@1", {**params, "loops": 4}, {"x": SEQ})
    four.load_state_dict(one.state_dict())  # the same parameters fit any number of loops
    x = torch.randn(1, 5, 16)
    assert not torch.allclose(one(x), four(x), atol=1e-3)


def test_a_new_dit_block_is_the_identity_until_its_gates_open() -> None:
    model = _module(*CASES[3][:3])
    x, cond = torch.randn(2, 16, 16), torch.randn(2, 16)
    assert torch.equal(model(x, cond), x)
    modulation = next(m for name, m in model.named_modules() if name.endswith("modulation"))
    torch.nn.init.normal_(modulation.weight)
    assert not torch.allclose(model(x, cond), x)
    assert not torch.allclose(model(x, cond), model(x, cond + 1))


def test_unpatchify_puts_each_token_in_its_own_patch() -> None:
    model = _module(*CASES[4][:3])
    proj = next(m for m in model.modules() if isinstance(m, torch.nn.Linear))
    torch.nn.init.ones_(proj.weight)
    x = torch.zeros(1, 16, 16)
    x[0, 5] = 1.0  # second row, second column of the 4 x 4 grid of patches
    image = model(x)[0, 0]
    assert (image[2:4, 2:4] == 16).all() and image.sum() == 16 * 4


def test_unpatchify_clip_undoes_the_order_of_a_conv3d() -> None:
    model = _module(*CASES[5][:3])
    proj = next(m for m in model.modules() if isinstance(m, torch.nn.Linear))
    torch.nn.init.ones_(proj.weight)
    clip = torch.zeros(1, 1, 8, 8, 8)
    clip[0, 0, 2:4, 0:4, 4:8] = 1.0  # the second moment, first row, second column
    cut = torch.nn.Conv3d(1, 16, (2, 4, 4), stride=(2, 4, 4), bias=False)
    torch.nn.init.ones_(cut.weight)
    again = model(cut(clip).flatten(2).transpose(1, 2))[0, 0]
    assert torch.equal(again > 0, clip[0, 0] > 0)


def test_wrong_sizes_are_explained() -> None:
    odd = analyze(_package("pack.attn.LatentAttention@1", {"d_model": 16, "num_heads": 5, "kv_rank": 4}, {"x": SEQ}))
    assert any("divisible" in d.message for d in odd.errors)
    bad = {"dim": 16, "patch_size": 4, "image_size": 32}
    patches = analyze(_package("pack.vision.Unpatchify@1", bad, {"x": IMAGE_TOKENS}))
    assert any("64 patches" in d.message for d in patches.errors)
    size = {"dim": 16, "patch_size": 4, "image_size": 32, "frames": 8}
    cubes = analyze(_package("pack.vision.UnpatchifyClip@1", {**size, "patch_frames": 2}, {"x": IMAGE_TOKENS}))
    assert any("256 cubes" in d.message for d in cubes.errors)
    uneven = analyze(_package("pack.vision.UnpatchifyClip@1", {**size, "patch_frames": 3}, {"x": IMAGE_TOKENS}))
    assert any("divisible" in d.message for d in uneven.errors)


@pytest.mark.parametrize("template_id", [t["id"] for t in [*modern_templates(), *video_templates()]])
def test_every_template_validates_and_passes_gradients_to_every_weight(template_id: str) -> None:
    template = get_template(template_id)
    assert template is not None
    package = ModelPackage.model_validate(template["package"])
    a = analyze(package)
    assert not a.errors, [d.message for d in a.errors]
    torch.manual_seed(0)
    model = _build(package)
    if template["task_id"] in ("diffusion", "flow_matching"):
        for module in model.modules():  # open the zero-initialised gates and output so gradients reach every layer
            if isinstance(module, torch.nn.Linear) and not module.weight.any():
                torch.nn.init.normal_(module.weight, std=0.02)
        shape = (2, *(int(d) for d in package.definitions["Model"].inputs[0].type.shape[1:]))
        inputs = [torch.randn(shape), torch.tensor([3.0, 40.0])]
        for extra in package.definitions["Model"].inputs[2:]:  # a source clip, an instruction
            inputs.append(torch.randn(shape) if extra.name == "source" else torch.randint(0, 259, (2, 12)))
        out = model(*inputs)
        assert out.shape == shape
        loss = out.square().mean()
    elif template["task_id"] == "vae":
        clip = torch.randn(2, *(int(d) for d in package.definitions["Model"].inputs[0].type.shape[1:]))
        recon, mu, logvar = model(clip)
        assert recon.shape == clip.shape and mu.shape == logvar.shape
        loss = recon.square().mean() + mu.square().mean() + logvar.square().mean()
    else:
        result = model(torch.randint(0, 8000, (2, 12)))
        logits, aux = result if isinstance(result, tuple) else (result, torch.zeros(()))
        assert logits.shape == (2, 12, 8000)
        assert "head" in a.ties
        loss = logits.logsumexp(-1).mean() + aux
    loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
