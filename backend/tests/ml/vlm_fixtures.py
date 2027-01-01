"""A tiny LLaVA-style vision-language model, its processor and an image-caption dataset, all built offline."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

CAPTIONS = {"red": "a red square", "blue": "a blue circle", "green": "a green square", "black": "a dark square"}
COLOURS = {"red": (200, 0, 0), "blue": (0, 0, 200), "green": (0, 200, 0), "black": (10, 10, 10)}


def build_tiny_vlm(folder: Path, whole_words: bool = False) -> Path:
    """Save a ~100k parameter LLaVA model with a CLIP image processor and a trained BPE tokenizer under ``folder``;
    ``whole_words`` gives a fixed word vocabulary instead, the same in every process."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import (
        CLIPImageProcessor,
        CLIPVisionConfig,
        LlamaConfig,
        LlavaConfig,
        LlavaForConditionalGeneration,
        LlavaProcessor,
        PreTrainedTokenizerFast,
    )

    corpus = [*CAPTIONS.values(), "describe this image briefly."]
    specials = ["<pad>", "<unk>", "<s>", "</s>", "<image>", "<|user|>", "<|assistant|>"]
    if whole_words:
        words = sorted({w for line in corpus for w, _ in pre_tokenizers.Whitespace().pre_tokenize_str(line)})
        tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate([*specials, *words])}, unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tk.add_special_tokens(specials)
    else:
        tk = Tokenizer(models.BPE(unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=140, special_tokens=specials))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )
    template = (
        "{% for m in messages %}{{ '<|user|>' if m['role']=='user' else '<|assistant|>' }}"
        "{% for c in m['content'] %}{% if c['type']=='image' %}<image>{% else %}{{ c['text'] }}{% endif %}{% endfor %}"
        "</s>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    tok.chat_template = template
    vision = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
        projection_dim=16,
    )
    text = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=tok.pad_token_id,
    )
    config = LlavaConfig(
        vision_config=vision,
        text_config=text,
        image_token_index=tok.convert_tokens_to_ids("<image>"),
        vision_feature_select_strategy="default",
        vision_feature_layer=-1,
    )
    import torch

    torch.manual_seed(0)
    model = LlavaForConditionalGeneration(config)
    image_processor = CLIPImageProcessor(size={"shortest_edge": 28}, crop_size={"height": 28, "width": 28})
    processor = LlavaProcessor(
        image_processor=image_processor,
        tokenizer=tok,
        patch_size=14,
        num_additional_image_tokens=1,
        vision_feature_select_strategy="default",
        chat_template=template,
    )
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(folder))
    processor.save_pretrained(str(folder))
    return folder


def build_pairs(root: Path, repeats: int = 3) -> Path:
    """An image-text dataset: four coloured squares, each with ``repeats`` copies; the first two are validation."""
    rows = []
    for name, rgb in COLOURS.items():
        for i in range(repeats):
            image = root / "images" / f"{name}{i}.png"
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40 + i, 30), rgb).save(image)
            split = "validation" if name in ("green", "black") and i == 0 else "train"
            rows.append({"image": f"images/{name}{i}.png", "caption": CAPTIONS[name], "split": split})
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root
