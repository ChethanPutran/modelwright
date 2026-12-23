"""Images from prompts (``image.diffusion``, D25 phase 4b): classes take turns, each image is saved under its label,
the seed fixes the images, and a real (tiny, random) diffusers pipeline loads and draws through the same code."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from backend.core.engines.data_generation import GENERATOR_KINDS, GenerationContext, default_document, generate, parse
from backend.core.engines.data_generation.kinds.diffusion import DiffusionSettings, load_pipeline

needs_diffusers = pytest.mark.skipif(importlib.util.find_spec("diffusers") is None, reason="needs the diffusion extra")


class FakePipeline:
    """A diffusers pipeline's call: one flat image per prompt, its colour from the prompt and the seed."""

    device = "cuda:0"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        seed = int(kwargs["generator"].initial_seed())
        size = (kwargs["width"], kwargs["height"])
        images = [
            Image.new("RGB", size, (len(p) * 9 % 256, seed % 256, i * 40)) for i, p in enumerate(kwargs["prompt"])
        ]
        return type("Output", (), {"images": images})()


def _document(**settings: Any) -> dict[str, Any]:
    document = default_document(GENERATOR_KINDS["image.diffusion"])
    document["settings"] |= {"image_size": 64, **settings}
    return document


@needs_diffusers
def test_classes_take_turns_and_each_image_is_saved_under_its_label(tmp_path: Path) -> None:
    fake = FakePipeline()
    progress: list[float] = []
    ctx = GenerationContext(
        seed=7, work_dir=tmp_path, model_loader=lambda s: fake, progress=lambda f, m: progress.append(f)
    )
    document = _document(
        prompts=[{"label": "cat", "prompt": "a photo of a cat"}, {"label": "dog", "prompt": "a dog"}],
        batch_size=2,
        negative_prompt="blurry",
        guidance_scale=4.0,
        steps=2,
    )
    result = generate(parse(document), 5, ctx)
    assert [r.fields["label"] for r in result.records] == ["cat", "dog", "cat", "dog", "cat"]
    assert all(r.image and r.image.parent.name == r.fields["label"] for r in result.records)
    with Image.open(result.records[0].image) as first:
        assert first.size == (64, 64)
    assert [len(call["prompt"]) for call in fake.calls] == [2, 2, 1]
    assert fake.calls[0]["negative_prompt"] == ["blurry", "blurry"] and fake.calls[0]["num_inference_steps"] == 2
    assert progress[-1] == 1.0 and ctx.metrics["device"] == "cuda:0"

    again = generate(
        parse(document), 5, GenerationContext(seed=7, work_dir=tmp_path / "b", model_loader=lambda s: fake)
    )
    assert [r.image.read_bytes() for r in again.records] == [r.image.read_bytes() for r in result.records]


def test_the_settings_refuse_paths_and_odd_sizes() -> None:
    assert DiffusionSettings().model == "stabilityai/sd-turbo" and DiffusionSettings().steps == 1
    with pytest.raises(ValidationError, match="org/name"):
        DiffusionSettings(model="/etc/models/sd")
    with pytest.raises(ValidationError, match="org/name"):
        DiffusionSettings(model="../../x")
    with pytest.raises(ValidationError, match="multiple of 8"):
        DiffusionSettings(image_size=100)
    assert GENERATOR_KINDS["image.diffusion"].warning and GENERATOR_KINDS["image.diffusion"].calls_model


def _tiny_pipeline(folder: Path) -> Path:
    """A Stable Diffusion pipeline with tiny random weights, saved as a model folder (no download)."""
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    torch.manual_seed(0)
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1} | {f"{w}</w>": i + 2 for i, w in enumerate("abcdefgh")}
    (folder / "vocab.json").write_text(json.dumps(vocab))
    (folder / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(str(folder / "vocab.json"), str(folder / "merges.txt"), model_max_length=32)
    text_config = CLIPTextConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    unet = UNet2DConditionModel(
        sample_size=32,
        block_out_channels=(8, 16),
        layers_per_block=1,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=16,
        attention_head_dim=2,
        norm_num_groups=4,
    )
    vae = AutoencoderKL(
        block_out_channels=(8, 8),
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        norm_num_groups=4,
        sample_size=64,
    )
    pipeline = StableDiffusionPipeline(
        vae=vae,
        text_encoder=CLIPTextModel(text_config),
        tokenizer=tokenizer,
        unet=unet,
        scheduler=EulerDiscreteScheduler(steps_offset=1),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    model = folder / "model"
    pipeline.save_pretrained(model)
    return model


@needs_diffusers
def test_a_real_pipeline_loads_from_a_folder_and_draws_the_images(tmp_path: Path) -> None:
    pipeline = load_pipeline(str(_tiny_pipeline(tmp_path)))
    ctx = GenerationContext(seed=0, work_dir=tmp_path / "out", model_loader=lambda s: pipeline)
    result = generate(parse(_document(prompts=[{"label": "a", "prompt": "a b c"}], batch_size=2)), 3, ctx)
    assert len(result.records) == 3
    with Image.open(result.records[2].image) as image:
        assert image.size == (64, 64) and image.mode == "RGB"
    assert ctx.metrics["device"] == "cpu"
